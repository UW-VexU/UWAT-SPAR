# Field calibration plan (L18, spec V2)

Written November 26, 2026. This is the plan for finding the field in real livestream frames, the
step that turns pixels into field positions. It goes with section 6.3 of
[the V2 spec](SPAR_Repo_Spec_V2.md).

## The grid is drawn, not detected

The tile grid in the vrc.ai demo, and in SPAR's QA videos, is the output of calibration, not its
input. We detect a few known floor points, fit the homography, and then draw the grid back onto
the frame with it. If the drawn lines sit on the real tape and walls, the calibration is right.

What already exists in `spar_perception/calib/homography.py`:

| Function | What it does |
|---|---|
| `floor_landmarks()` | Keeps only the scene landmarks on the floor (z = 0). Only these can go in a floor homography |
| `fit_homography()` | Fits image to field from 4 or more point pairs with OpenCV RANSAC, and reports `rms_px` |
| `image_to_field()`, `field_to_image()` | Maps points both ways. `field_to_image()` is what draws the grid |
| `point_covariance()` | Position uncertainty from pixel noise |
| `smooth_homographies()` | Smooths per-frame fits over time for one camera |

What's missing is finding the floor points in real frames.

## What the streams show

From the five livestream screenshots in `tests/fixtures/frames/` (the same REC Foundation event as
the vrc.ai demo):

- **Tile seams are barely visible**, so they are not a reliable feature.
- **Clear features:** the white Midfield tape (a diamond in the field frame), the double white
  autonomous line, the bottoms of the far and side walls, the two far corners, and the goal bases.
- **The near corners are often off-screen**, cut off by the bottom of the frame.
- **The overlay covers parts of the field:** the countdown number in the middle and the alliance
  panel on the right. These regions must be masked out before any detection.
- The camera is wide-angle, so lens distortion near the frame edges is possible.

The field points come from `scenes/override/landmarks.yaml` and `scene.yaml` `regions`: the inside
corners of the perimeter at ±1.7832 m, the Midfield tape corners at ±0.5981 m on the axes, the nine
goal base centers, and the autonomous line from `corner_red_far` to `corner_blue_near`. Only
floor-level points (z = 0) go into a fit. The top of the wall is 29 cm higher, on a different
plane, and would bend the homography.

## Steps, in order

### 1. Click calibration and grid overlay (no ML, start now)

- **`calib/clicks.py`:** a small OpenCV window where someone clicks 6 to 10 floor landmarks on one
  frame of a stream, choosing each landmark's name from `landmarks.yaml`. Good picks are the two far
  corners, the four Midfield tape corners and a few goal bases. Saved under
  `$SPAR_DATA/calib/<stream_id>.yaml` and reused for the whole stream, since livestream cameras
  barely move.
- **Grid overlay in `spar-viz`:** draw through `field_to_image()`:
  - the field outline at the wall's inside face (±1.7832 m)
  - interior tile lines at 0, ±0.6096 and ±1.2192 m in x and in y (2 ft tiles, centered on the
    field origin)
  - the Midfield diamond, the autonomous line, and a marker at each goal base
- **Check:** click a few extra landmarks that are left out of the fit, and report their
  reprojection error in pixels.
- **Done when:** the grid sits on the tape and walls in all five screenshots, with held-out error
  reported for each.

This step also gives hand-checked ground truth for testing steps 2 and 3, and it is enough for the
first QA videos.

**Status (December 3, 2026): done on the five screenshots.**

```bash
uv run spar perception calib-click frame.jpg --stream <youtube_id>      # click, fit, save
uv run spar perception calib-fit $SPAR_DATA/calib/<youtube_id>.yaml     # refit after editing
uv run spar viz overlay $SPAR_DATA/calib/<youtube_id>.yaml frame.jpg    # draw the grid
```

`calib-click` opens a matplotlib window (the headless OpenCV build has no GUI) with a small field
map that shows which landmark it wants. Left click places it, right click or `s` skips it, `u`
goes back, enter finishes. Zoom with the toolbar for precise clicks. `--hold-out` names landmarks
to leave out of the fit as a check. For a video, `--at <seconds>` takes the frame and
`--recorded-on` runs the training data cutoff check.

| Frame | Fit landmarks | Fit rms | Held out | Held-out rms |
|---|---|---|---|---|
| Screenshot_1 | 8 | 2.3 px | 2 | 5.0 px |
| Screenshot_2 | 9 | 2.9 px | 3 | 2.2 px |
| Screenshot_3 | 9 | 2.6 px | 3 | 4.1 px |
| Screenshot_4 | 11 | 2.6 px | 3 | 4.1 px |
| Screenshot_5 | 9 | 2.9 px | 3 | 3.5 px |

The clicks are in `tests/fixtures/calib/`, and `scenes/override/tests/test_calibration.py` refits
them on every test run. Screenshot_4 was read landmark by landmark from zoomed crops. The other
four started from Screenshot_4's points, shifted by image registration (they are screen captures
of the same camera, offset by a few pixels), and each point was then checked against its frame,
with hidden ones dropped. They should be clicked again with `calib-click` by someone at a real
screen; the held-out numbers above are only as good as these readings.

What the screenshots showed:

- **The grid sits on the tape and walls** across the visible field, including the far wall bottom
  and the long diagonals out to the edges. Lens distortion is small enough to skip for now
  (step 4).
- **The four places where the diagonals meet the Midfield tape are the best landmarks.** They are
  sharp tape junctions in the middle of the frame. They are in `landmarks.yaml` as
  `midfield_red_far`, `midfield_red_near`, `midfield_blue_far` and `midfield_blue_near`, halfway
  along each Midfield edge, and are the inner corners of the Quadrant polygons.
- **The Autonomous Line is a pair of strands about 6 cm apart.** Click the middle of the pair
  where it meets the Midfield tape. Clicking one strand put a point 13 px off.
- **Goal bases:** take the bottom middle of the goal and move up by about a quarter of its width,
  to the middle of the base. The Midfield Goal clicked this way lands within 1 cm of the field
  center in the four frames where it shows, and goal R2 within 2 cm of its spot in all five.
- **The far corners are hidden behind the corner posts** in this view, so the visible bottom of
  the post is not the corner. The far wall bottom is clear, which makes it a good line for step 3.
- **The fit drops bad clicks without RANSAC.** OpenCV's RANSAC kept throwing away good goal
  clicks near the edges, because four-point samples from clicks bunched in the middle extrapolate
  badly. The click fit is least squares instead. Each click is left out in turn, the one whose
  removal leaves the best fit is the suspect, and it is dropped if it is more than 12 px from the
  fit of the others.

### 2. Goal-based automatic fit

- **`calib/goals.py`:** take the detector's goal boxes, use the bottom middle of each as the goal's
  base, and match them to the scene's goals by kind (red, blue, neutral). On the first frame,
  search the small set of kind-consistent assignments and keep the one with the lowest error. After
  that, match each detection to the nearest projected goal. Fit with `fit_homography()`.
- Nine goals give up to nine floor points per frame, and four are enough.
- The bottom of a goal box is the near edge of its base, not its center, so shift it about half a
  base away from the camera, as L17b does for robots.
- Until YOLO26 is trained, build and test this with hand-drawn goal boxes on the screenshots.
- **Done when:** the automatic fit agrees with the click fit from step 1 within a few pixels on the
  screenshots, and later on the first 20 matches.

### 3. Line refinement (`calib/find_field.py`)

- Mask out the overlay regions (from the stream's overlay layout file in `configs/ingest/overlays/`)
  and everything above the walls.
- Threshold the white tape and find the wall bottoms. Detect line segments with OpenCV's LSD or a
  Hough transform.
- Match segments to the model lines: the four Midfield edges, the autonomous line pair and the wall
  bottoms. Refine the homography by minimizing each segment's distance to its projected model line.
- Lines extend to where they cross, which recovers the near corners even when they are off-screen.
- **Done when:** refinement lowers held-out error compared with goals alone, or fills in frames
  where too few goals are visible.

### 4. Lens check

If the drawn grid lines bend away from the real wall bottoms toward the edges of the frame, the
wide-angle lens is distorting the picture. Fit one radial distortion term per stream from lines that
should be straight (the wall bottoms), and undistort points before the homography.

### 5. Keypoint model, only if needed

If steps 2 and 3 fail on too many streams, train a YOLO26-pose model on about 20 field keypoints
(corners, Midfield tape corners, goal bases, autonomous line ends), as sports field registration
does. This replaces the old `calib/landmarks.py` plan. Skip it unless the error numbers ask for it.

## Outputs and checks

- Every processed frame writes a row to `camera.parquet` (schema 0.2.0): the smoothed homography,
  the method used (`goals`, `lines`, `clicks` or `held`), points used and kept, `rms_px`, and an
  `ok` flag.
- A jump in error marks a camera move, which triggers a fresh fit.
- The QA video shows the grid on every frame, so a bad stretch is visible at a glance.
- Later, scrimmage ground truth (overhead AprilTags) gives position error in meters, which is the
  number the paper reports.

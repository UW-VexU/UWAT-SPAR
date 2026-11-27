# SPAR repository specification, V2

**SPAR: Synthetic Play from Archived Replays**

Owner: Leo Xie. Spec version 2.0, November 26, 2026. Replaces V1 (`docs/SPAR_Repo_Spec_V1.md`, October 28, 2026).
Written against the repo as of commit `a01f509` (October 29, 2026). Library facts checked October 22 and November 26, 2026.

Section 0 says what changed and how it maps onto the README task list. Sections 1 to 4 describe SPAR and the repo. Section 5 defines the shared data contracts. Section 6 specifies every package. Sections 7 to 11 cover the one-command run, outside interfaces, environments, dependencies and the build plan. Section 12 lists open items, and section 13 explains the VEX terms.

Function names and file names for code that does not exist yet are proposals. Keep the contracts in section 5 stable, because other code depends on them.

---

## 0. What changed from V1, and why

In November 2026 a public demo (the vrc.ai "VEX robotics Override AI classification model", posted as an Instagram reel) showed that a simple recipe works on real Override livestreams. It used a YOLO-style detector for robots, alliance plates and goals, a standard tracker, a field homography drawn as a tile grid over the video, and a 2D top-down view of the field. V2 adopts that recipe for stages 1 and 2, and reads everything from the YouTube stream itself, so SPAR needs no outside match API. Stages 3 to 6 are unchanged, and so is almost all code already built.

| Area | V1 | V2 |
|---|---|---|
| Match data | VEX Events API (access on request) | YouTube links only. Match name, team numbers, timer and scores are read from the stream overlay |
| Cutting streams into matches | Hand-typed times, then the API | Driven by the overlay: timer start and stop, match name |
| Detector | RF-DETR segmentation, trained mostly on teacher labels | Ultralytics YOLO26, trained on box labels. RF-DETR stays swappable behind the same interface |
| Labeling | Every Pin's half colors, Cup orientation and stack level | Boxes for robots, alliance plates, goals and Toggles, plus boxes on visible Pin halves in goal crops |
| Field calibration | Floor lines extended, then a learned landmark model | Goal detections at their known positions first, floor lines second, clicks as fallback. The projected tile grid is the visual check |
| Task state for the score check | Built from object tracks with full stack detail | Built from field readers: visible Pin halves per goal by color, Toggle faces, robots in the Midfield. Object tracks become optional |
| Score check reference | Final score from the API | Final score and autonomous winner read from the overlay |
| Quality check | None | An annotated video with the grid overlay and a 2D field view for every match (`spar-viz`) |
| Running it | Many commands | One command: `spar grab <youtube-url>` |
| License | Apache-2.0 core, AGPL only in a baselines extra (README rule 4) | AGPL-3.0 for the repo, because Ultralytics is now core. `bpy` stays in `render/` (GPL-3.0) |
| Dates | Foundations by Nov 8, perception by Nov 29 | Re-planned from Nov 30 (section 11) |

**Unchanged:** the schema contract (plus two new layers), the Override scene rules and scoring, ByteTrack tracking through `trackers`, identity, heading, the Kalman and RTS smoother, events, actions, strategy codes, the catalog and start states, the plan-level simulator, pre-registration and the cutoff guard, and the plans for learning, evaluation, scrimmage ground truth and rendering.

### Why this is easier

- **No waiting on API access.** A list of YouTube links is enough to start.
- **Fewer, simpler labels.** Boxes on robots, plates, goals and Toggles take seconds per frame. Per-Pin attributes and stack levels took minutes.
- **The score comes from what the camera sees.** A Pin half scores only if it is visible (SC3), so counting the visible halves on each goal by color is close to the scoring quantity itself.
- **Goals are free landmarks.** Nine goals sit at known positions, so detecting them calibrates the camera on every frame with no clicking.
- **Every match gets a QA video.** Anyone can see at a glance whether the grid sits on the tile seams and the dots follow the robots.

### Task changes for the README

| Task | V2 |
|---|---|
| L4 (Events API client) | **Dropped.** Delete `events_api.py`. `counts.py` counts from the registry |
| E1 (stream list and registry) | Same, with YouTube links per event in `configs/ingest/sources/`, plus the new registry columns in section 6.2 |
| E2 (download) | Same |
| E3 (cut) | Overlay-driven: the cut uses the overlay reader (new E8). No hand-typed times |
| **E8 (new)** | Overlay reader `overlay.py`: layouts, timer, period, match name, team numbers, scores |
| E4 (labels) | Simpler: the box classes in section 5.2, about 300 frames, plus 300 goal crops with visible Pin halves. No per-Pin attributes |
| E5 (auto-labeler) | Optional. Use it only to pre-draw robot and goal boxes if that speeds up E4 |
| E7 (detector) | YOLO26 (Ultralytics) detect model, plus a second YOLO26 model for goal crops. RF-DETR becomes a comparison |
| L15 (object tracks) | Deferred. The score check no longer needs it. Keep it for later events work |
| L17 (perception run) | Same, plus it writes `camera.parquet` and `field.parquet`, and calls `spar viz` |
| L18 (find the field) | Goal-based calibration first (L18a becomes the refinement), clicks as fallback, grid reprojection as the check |
| **L19 (new)** | Field readers (goal reader, Toggle reader) and the visible-halves task state in the Override scene |
| **L20 (new)** | `spar-viz`: 2D field view, grid overlay, QA video |
| **L21 (new)** | `spar grab`: one command from a YouTube link to episodes and QA videos |
| README rule 4 | Changes: Ultralytics may be in the core path, and the repo is AGPL-3.0. GPL `bpy` stays in `render/` |

---

## 1. What SPAR does

SPAR turns livestream video of VEX robot matches into multi-robot training data. It checks that data against the score shown at the end of each match, then combines it with simulation to train robot policies and to search for strategies nobody has played yet.

It works in six stages:

1. **Grab and cut.** Download event livestreams from YouTube, read the overlay (timer, match name, team numbers, scores), and cut each stream into matches.
2. **Detect, calibrate, track.** A YOLO26 model finds robots, alliance plates, goals and Toggles. The goals, which sit at known positions, give the camera-to-field homography on every frame. Robots are tracked, given identities from the overlay's team list, and mapped onto the field with heading and velocity.
3. **Field state and score check.** Read how many Pin halves of each color are visible on each goal and which way each Toggle faces. Compute the score and compare it with the overlay's final score.
4. **Behavior.** Extract events (a Pin half added to a goal, a Toggle flipped) and a short readable strategy code for each alliance.
5. **Learn.** Replay real matches in a fast simulator, clone real playing styles, and improve them with multi-agent RL.
6. **Search.** Run many differently configured training runs to find new strategies, then seal the candidate list and test it against later real matches, scrimmages and our robots.

Every match also gets a QA video: the stream with the projected tile grid and labeled boxes, next to a 2D field view with robots, headings, goals and Toggles.

Synthetic data appears in three places: rendered video to train and test perception, synthetic episodes to scale up learning, and the simulator where the whole strategy search runs.

The test case is **VEX Override** (2026 to 2027 season). The README's rules still apply:

1. Nothing outside `scenes/` may mention Override or any other game.
2. Stages talk only through files in the formats from `spar-schema`. The one exception is `spar-learn` running `spar-sim` in-process.
3. `spar-schema` stays light (Pydantic, PyArrow, PyYAML, Python 3.11 and up).
4. **Changed:** Ultralytics (AGPL-3.0) may be used in the core path, and the repo is licensed AGPL-3.0. `bpy` (GPL-3.0) is used only in `render/`.
5. Training data cutoff: footage recorded after November 30, 2026 may be downloaded but not processed until `spar eval seal` has run.

---

## 2. Scope

| In the SPAR repo | Outside the SPAR repo |
|---|---|
| Scene specs and the shared schema | The Isaac Lab physics simulator and hardware policy training (separate physics repo) |
| YouTube source lists, download, overlay reading, cutting | Code that runs on the robots (the team's existing robot code) |
| Detection, calibration, tracking, identity, heading, field readers | Raw video files and built datasets (kept in storage, never in git) |
| Task state, score check, events, strategy codes | |
| QA videos and the 2D field view | |
| Dataset catalog and converters to common RL formats | |
| Synthetic video rendering and error injection (own environment) | |
| Scrimmage ground truth tools | |
| Plan-level simulator, behavior cloning, multi-agent RL, strategy search | |
| Metrics, statistics, pre-registration | |

---

## 3. Architecture

```mermaid
flowchart TD
    SCHEMA["spar-schema<br/>scene spec + episode format<br/>(used by every package and the physics repo)"]

    YT["YouTube links<br/>configs/ingest/sources/"] --> INGEST["spar-ingest<br/>download, overlay reading, cutting"]
    INGEST -->|matches with scores and rosters| PERC["spar-perception<br/>YOLO26, goal calibration, tracking, field readers"]
    RENDER["render/ (Blender, own environment)<br/>synthetic frames + exact labels"] -->|frames, labels| PERC
    PERC -->|tracks, camera, field readings| STATE["spar-state<br/>task state, score check, events, strategy codes"]
    PERC --> VIZ["spar-viz<br/>QA video, grid overlay, 2D field view"]
    STATE --> VIZ
    STATE -->|episodes| DATA["spar-data<br/>catalog, converters"]
    DATA -->|episodes, event times| SIM["spar-sim<br/>plan-level simulator (JAX)"]
    SIM --> LEARN["spar-learn<br/>cloning, multi-agent RL, multi-run search"]
    LEARN --> EVAL["spar-eval<br/>metrics, statistics, pre-registration"]

    DATA -->|start states| PHYS[["Physics repo (Isaac Lab)<br/>outside this repo"]]
    LEARN -->|strategies, opponents| PHYS
    PHYS -->|rollouts, ONNX policies| LEARN
    PHYS -->|policy| ROBOTS[["VEX U robots<br/>team robot code"]]
    ROBOTS -->|logs| GT["spar-gt<br/>scrimmage ground truth"]
    GT -->|ground truth| EVAL
    GT -.->|scrimmage video| INGEST
    RENDER -->|rendered episodes| EVAL
```

### Stages 1 to 3, tool by tool

```mermaid
flowchart TD
    SRC["YouTube links per event<br/>configs/ingest/sources/"] --> DL["Download<br/>yt-dlp, 1080p"]
    DL --> OV["Overlay reader<br/>layout match, timer digits, PaddleOCR for text"]
    OV -->|start, end, match name, teams, scores| CUT["Cut into matches<br/>offsets only, no re-encoding"]
    CUT -->|frames| DET["YOLO26 detector<br/>robot, plate_red, plate_blue, goal_*, toggle_*"]
    DET -->|goal boxes| CAL["Goal-based calibration<br/>goal bases ↔ scene positions, OpenCV RANSAC homography, smoothed"]
    LINES["Floor lines, clicks<br/>refinement and fallback"] --> CAL
    DET -->|robot boxes, masks, plate colors| TRK["ByteTrack (trackers)"]
    TRK --> ID["Identity<br/>plate color + overlay team list + motion, size in VEX U"]
    CAL --> FIELD["Field tracks<br/>ground point, heading, Kalman + RTS"]
    ID --> FIELD
    DET -->|goal boxes| GR["Goal reader<br/>YOLO26 on goal crops: visible Pin halves by color"]
    DET -->|Toggle boxes| TR["Toggle reader<br/>face color, touched by a robot"]
    CAL --> GR
    GR --> FS["field.parquet"]
    TR --> FS
    FIELD --> STATE["Task state + score check<br/>scene score() vs overlay score"]
    FS --> STATE
    CUT -->|overlay score| STATE
    STATE --> EV["Events + strategy codes"]
    CAL --> QA["QA video<br/>grid overlay + 2D field view"]
    FIELD --> QA
    FS --> QA
```

### Stages 5 and 6

Unchanged from V1.

```mermaid
flowchart TD
    EP["Episode files"] -->|start states| PSIM["Plan-level simulator (JAX)<br/>action times fitted from mined events"]
    EP --> BC["Clone real styles<br/>behavior cloning, strategy code as input"]
    BC -->|cloned styles| POOL["Opponent pool<br/>cloned styles, past candidates, exploiters"]
    BC -->|starting policy| RUNS["Many runs, each set differently<br/>Hydra multirun, MAPPO in JaxMARL, KL penalty to cloned play"]
    POOL -->|opponents| RUNS
    PSIM --> RUNS
    RUNS --> ARCHIVE["MAP-Elites archive (pyribs)<br/>best strategy per region of strategy-code space"]
    ARCHIVE -.->|bonus for empty regions| RUNS
    ARCHIVE --> CAND["Candidates<br/>beat cloned styles, farther than the coder threshold"]
    CAND -->|attacked by| EXPL["Exploiters"]
    EXPL -->|survivors| SEAL["Seal the list<br/>SHA-256, signed git tag, public timestamp"]
    SEAL --> T1["Later real play"]
    SEAL --> T2["Real outcomes vs team rating"]
    SEAL --> T3["Scrimmages"]
    SEAL --> T4["Robot autonomous (via physics repo)"]
```

---

## 4. Repository layout

Changes from the current repo are marked **new**, **changed** or **removed**.

```text
spar/
├── pyproject.toml
├── uv.lock
├── LICENSE                        changed: AGPL-3.0 (was Apache-2.0)
├── README.md                      changed: rule 4, task list (section 0)
├── scenes/
│   └── override/
│       ├── scene.yaml             changed: detector classes and roles, field tile grid, summary state arrays
│       ├── scoring.py             changed: also scores the visible-halves state
│       ├── state.py               changed: adds build_summary_state()
│       ├── events.py              changed: events from field readings
│       └── ...                    (landmarks, strategy code, sim, tests as now)
├── packages/
│   ├── spar-schema/               changed: camera and field layers, schema 0.2.0
│   ├── spar-ingest/
│   │   └── src/spar_ingest/
│   │       ├── sources.py         new: YouTube source lists
│   │       ├── streams.py         yt-dlp
│   │       ├── overlay.py         new: overlay reader
│   │       ├── cut.py             changed: overlay-driven
│   │       ├── registry.py
│   │       ├── counts.py          changed: counts from the registry
│   │       └── events_api.py      removed
│   ├── spar-perception/
│   │   └── src/spar_perception/
│   │       ├── detect/            changed: YOLO26 train and infer, RF-DETR as a comparison
│   │       ├── calib/
│   │       │   ├── goals.py       new: goal-based calibration
│   │       │   ├── find_field.py  floor lines (refinement)
│   │       │   ├── clicks.py      new: click fallback tool
│   │       │   └── homography.py  built
│   │       ├── track/             built (ByteTrack, identity), identity gains plate and overlay cues
│   │       ├── readers/           new: goal reader, Toggle reader
│   │       ├── filter/, heading.py   built
│   │       ├── objects.py         deferred
│   │       ├── autolabel/         optional pre-labeling
│   │       └── run.py             one match to tracks, camera and field readings
│   ├── spar-viz/                  new: 2D field view, grid overlay, QA video
│   ├── spar-cli/                  changed: adds `spar grab`
│   ├── spar-state/                changed: summary task state, overlay score reference
│   ├── spar-data/, spar-gt/, spar-sim/, spar-learn/, spar-eval/   as now
├── render/                        GPL-3.0, own environment
├── configs/
│   ├── ingest/
│   │   ├── sources/               new: one YAML per event with YouTube links
│   │   └── overlays/              new: one YAML per overlay layout, with template images
│   ├── perception/                YOLO26 training configs, reader configs
│   └── eval/prereg.yaml
├── docker/, docs/, scripts/, tests/
```

---

## 5. Shared contracts (`spar-schema`)

### 5.1 Units and frames

Unchanged. SI units. One field frame per scene following ROS REP 103. Origin at the field center. In Override, x points toward the blue Alliance Station and y away from the audience (`landmarks.yaml`). This still has to be confirmed with the physics repo. Episode time is seconds from the start of autonomous.

### 5.2 Scene spec additions

Three additions to `scene.yaml`. Generic code reads them by role, so nothing in `packages/` names an Override class.

**Detector classes and roles.** Each class has a role that tells generic code what to do with it.

```yaml
detector:
  classes:
    robot:          {role: agent}
    plate_red:      {role: alliance_marker, alliance: red}
    plate_blue:     {role: alliance_marker, alliance: blue}
    goal_red:       {role: landmark, matches: {kind: alliance_red}}
    goal_blue:      {role: landmark, matches: {kind: alliance_blue}}
    goal_neutral:   {role: landmark, matches: {kind: [neutral_short, neutral_tall]}}
    toggle_red:     {role: element_state, element: toggle, value: {face: red}}
    toggle_blue:    {role: element_state, element: toggle, value: {face: blue}}
    toggle_yellow:  {role: element_state, element: toggle, value: {face: yellow}}
  optional:         [cup, pin]          # for object tracks later, not needed for the score
  crop_reader:                          # second model, run on goal crops
    element: goal
    classes:
      half_red:     {count: visible_halves, color: red}
      half_blue:    {count: visible_halves, color: blue}
      half_yellow:  {count: visible_halves, color: yellow}
```

**Field grid.** For the grid overlay and the 2D view.

```yaml
field:
  tile_m: 0.6096                        # 2 ft foam tiles
  tiles: [6, 6]
```

**Summary task state.** A second, lighter form of the Override task state that perception can fill without stack detail.

```yaml
state:
  # existing stack arrays stay: kind, pin_color, cup_opaque_lower, crowded, toggle_face, toggle_set
  visible_halves: {dims: [goal, color], dtype: int16, colors: [red, blue, yellow]}   # new
  # robots_in_midfield: {dims: [alliance], dtype: int8} already exists and is reused
```

### 5.3 Scoring plugin

`score(state, xp)` keeps its signature. It now accepts either form of the state:

- **Stack form** (as built): visibility worked out from Cup orientation and crowded sockets. Used by the simulator and by tests.
- **Summary form** (new): `visible_halves[goal, color]` is used directly. Red and blue halves score 5 for their alliance. Yellow halves score 10 for the owner, set by the quadrant's Toggle (or the Midfield count for the Midfield goal). Robots in the Midfield score 8 each, and the autonomous bonus is unchanged.

A unit test builds the same field in both forms and checks the scores agree.

### 5.4 Strategy code

Unchanged (`strategy_code.yaml`). The `goal_order` and `toggle_share` fields now come from field readings in place of object tracks.

### 5.5 Episode format

Two new layers, `camera.parquet` and `field.parquet`. Schema version 0.2.0 (minor bump, since only optional layers are added).

```text
<episode_id>/
├── episode.json      meta (changed: video and overlay fields)
├── tracks.parquet    robots over time (as built)
├── camera.parquet    new: homography per frame and its quality
├── field.parquet     new: goal and Toggle readings over time
├── objects.parquet   optional now (as built)
├── events.parquet    as built
├── state.parquet     as built
├── actions.parquet   as built
├── strategy.json     as built
└── outcome.json      changed: sources are the overlay
```

**`episode.json` changes**

| Key | Type | Meaning |
|---|---|---|
| `video` | object | `source: "youtube"`, `stream_id` (the YouTube video ID), `url`, `start_s`, `end_s`, `fps`, `resolution` |
| `overlay` | object | `layout`, `match_name`, `red_teams`, `blue_teams`, `read_conf` |
| `event` | object | Name, date and program, from the source list |
| `roster` | object | Agent ID to team number and alliance, from the overlay |

**`camera.parquet`**, one row per processed frame

| Column | Type | Meaning |
|---|---|---|
| `t`, `frame` | float64, int32 | Time and frame index |
| `H` | list<float64>[9] | Image-to-field homography, row major, after smoothing |
| `method` | str | `goals`, `lines`, `clicks` or `held` (kept from earlier frames) |
| `n_points`, `n_inliers` | int16 | Landmarks used and kept |
| `rms_px` | float32 | Reprojection error over inliers |
| `ok` | bool | Within the error threshold |

**`field.parquet`**, one row per element per reading (goals and Toggles)

| Column | Type | Meaning |
|---|---|---|
| `t`, `frame` | float64, int32 | Time and frame index |
| `element_id` | str | Scene ID, for example `R2` or `T_blue_1` |
| `kind` | str | `goal` or `toggle` |
| `visible_red`, `visible_blue`, `visible_yellow` | int16 or null | Goals: visible Pin halves by color |
| `face` | str or null | Toggles: `red`, `blue` or `yellow` |
| `touched` | bool or null | Toggles: a robot box overlaps it |
| `conf` | float32 | Reader confidence |
| `provenance` | str | `detected`, `rendered`, `human`, ... as for tracks |

**`outcome.json`**: `{"points_red": int, "points_blue": int, "autonomous_winner": "red" | "blue" | "tie" | "none", "sources": {"final": "overlay", "autonomous": "overlay"}, "read_conf": float}`

### 5.6 Data root

As in V1, plus:

```text
$SPAR_DATA/
├── registry/         sources.parquet (new), streams.parquet, matches.parquet
├── calib/            new: click fallbacks per stream, overlay templates seen
├── qa/               new: one QA video per episode
└── labels/           frames/ (box labels), goal_crops/ (visible-half labels), render/
```

### 5.7 Versioning

Unchanged rules. Schema goes to 0.2.0 with the two new layers. The physics repo only needs to move its pin if it wants to read them.

---

## 6. Packages

Each subsection lists purpose, status, modules, API, CLI and "done when". Built parts are listed briefly.

### 6.1 `spar-schema`

**Status.** Built: scenes, episode tables, reader and writer, task state, start states, actions, cutoff check.

**Changes.** Add `CAMERA_SCHEMA` and `FIELD_SCHEMA`, writer and reader support, the new `episode.json` fields, and the `detector`, `field.tile_m`, `field.tiles` and summary state keys in `SceneSpec`. Bump to 0.2.0.

**Done when.** Round trips of the new layers pass in CI, and the toy scene in the tests gains a `detector` block.

### 6.2 `spar-ingest`

**Purpose.** From YouTube links to cut matches, with match name, rosters and scores, and no outside API.

**Modules**

| Module | Contents |
|---|---|
| `sources.py` | Reads `configs/ingest/sources/<event>.yaml` (event name, date, program, YouTube video or playlist URLs, which field each stream shows, notes) into `registry/sources.parquet`. The event date feeds the cutoff guard |
| `streams.py` | yt-dlp wrapper: best stream up to 1080p, resumable, stored as `raw/streams/<youtube_id>.mp4`, registered in `streams.parquet` |
| `overlay.py` | **New.** Recognizes the stream's overlay layout by template matching against `configs/ingest/overlays/*.yaml`. Reads, inside each layout's boxes: the timer (digit templates, every sampled frame), the period label, the match name, both alliances' team numbers, and both scores (PaddleOCR on a few frames per match, majority vote). Also flags frames where the overlay is missing (replays, crowd shots, other fields) |
| `cut.py` | Finds each match from the overlay: autonomous starts when the timer starts at the autonomous length, the match ends when the driver timer reaches zero. Takes the final score after the settle time in the scene (`match_end` has a 5 s delay) or from the results screen, and the autonomous winner at the end of autonomous. Rejects segments without a full view of one field and records why. Writes offsets only. Calls `require_processable` before cutting |
| `registry.py` | Read and write `sources.parquet`, `streams.parquet`, `matches.parquet` |
| `counts.py` | Matches by program and event, and how many survive each stage |
| `events_api.py` | **Removed** |

**Overlay layout file** (`configs/ingest/overlays/<name>.yaml`), boxes in pixels of a 1920 × 1080 frame:

```yaml
name: tm_default_2026
template: tm_default_2026.png      # a crop that identifies this layout
boxes:
  timer: [x, y, w, h]
  period: [x, y, w, h]             # AUTONOMOUS, DRIVER, ...
  match_name: [x, y, w, h]         # e.g. QUAL 4
  red_teams: [x, y, w, h]
  blue_teams: [x, y, w, h]
  red_score: [x, y, w, h]
  blue_score: [x, y, w, h]
digits: digits/                    # templates for the timer font
```

Most events use the same Tournament Manager overlay, so a handful of layouts should cover most streams. A stream whose layout is not recognized is skipped and listed, so someone can add its layout once.

**`matches.parquet` columns:** `match_id`, `stream_id`, `url`, `start_s`, `end_s`, `event`, `program`, `match_name`, `red_teams`, `blue_teams`, `score_red`, `score_blue`, `autonomous_winner`, `overlay_layout`, `read_conf`, `rejected`, `reject_reason`, `recorded_on`.

**CLI**

```bash
spar ingest sources                       # load configs/ingest/sources/ into the registry
spar ingest download --event <name>
spar ingest overlay --stream <youtube_id> # debug: print what the overlay reader sees
spar ingest cut --event <name>
spar ingest count
```

**Done when.** Twenty matches from at least two events are cut with no hand-typed times. Start times, team numbers and final scores are checked by hand against the video, and the read rate of each field is reported.

### 6.3 `spar-perception`

**Purpose.** Frames to robot tracks on the field, a per-frame camera, and goal and Toggle readings.

**Status.** Built and tested on synthetic data: `calib/homography.py`, `filter/kalman.py`, `track/bytetrack.py`, `track/identity.py`, `heading.py`. The `FrameDetections` dataclass is the interface between any detector and the tracker, so changing the detector touches only `detect/`.

**Detector (`detect/`, E7).** Ultralytics YOLO26, fine-tuned on the box classes in section 5.2. Start with the detect task. Add the segment task if heading from boxes alone is too rough, since `heading.py` uses masks. The OBB task (rotated boxes) is an option for heading later. `infer.py` turns each frame's results into `FrameDetections`: robot boxes and masks, plus the alliance from the plate box inside or touching each robot box. Goal and Toggle boxes go to calibration and the readers. RF-DETR, trained on the same labels, is reported as a comparison and can replace YOLO26 if the license ever has to be permissive.

**Calibration (`calib/`).**

| Module | Contents |
|---|---|
| `goals.py` | **New, main method (L18).** Each goal box's bottom middle is close to the goal's base on the floor. Match goal detections to the scene's goals by kind and layout, with a small search over kind-consistent assignments for the first frame and nearest projected position after that. Fit with `fit_homography` (RANSAC). Nine goals give up to nine floor points per frame, and four are enough |
| `find_field.py` | Floor lines (wall bottoms, Midfield tape) extended to their crossings. Used to refine the goal fit, and when too few goals are visible |
| `clicks.py` | **New.** Fallback: someone clicks 4 or more floor landmarks once per stream. Saved under `$SPAR_DATA/calib/` and reused for the whole stream |
| `homography.py` | Built: fitting, smoothing, error |
| (QA) | Every frame's fit records `rms_px` and `ok` in `camera.parquet`. A jump in error marks a camera move, which triggers a fresh fit |

Only floor points may go in the fit. A goal box's top edge or a Toggle on the wall top is on a different plane and would bend the homography.

**Tracking and identity (`track/`).** ByteTrack and identity as built. Identity gains two cues:

- **Plate color** sets the alliance (the reel's `plate: red 87%`).
- **Overlay team list** gives the roster for the match. Robots within an alliance are told apart by motion and, in VEX U, by size, as built. Where a plate is large enough, PaddleOCR reads its team number, and votes over many frames settle the slot.

Goals and Toggles are never tracked. They are matched to their scene IDs every frame, which avoids the climbing track numbers in the reel.

**Field position and heading.** As planned in L17b: a box's bottom middle is the robot's near edge, so move it about half a robot away from the camera before smoothing. Heading from the mask axis and motion (`heading.py`). Kalman and RTS smoothing as built.

**Field readers (`readers/`, new, L19).**

| Module | Contents |
|---|---|
| `goal_reader.py` | For each goal, crop the frame around its box, extended upward to include the stack (the factor is in config). Run the second YOLO26 model on the crop, upsampled, to find visible Pin halves by color, and count them. Smooth counts over time with a running median. At each checkpoint, read after the settle time |
| `toggle_reader.py` | Toggle boxes give the face color directly. Match each one to its scene Toggle by nearest projected wall position. `touched` is true when a robot box overlaps it. Whether a Toggle is fully seated can't be seen, so it is assumed seated |
| `midfield.py` | Robots in the Midfield from field tracks, as `state.py` already does |

**`run.py` (L17).** One cut match through detect, calibrate, track, identify, heading, smooth and read. Writes `tracks.parquet`, `camera.parquet` and `field.parquet`.

**CLI**

```bash
spar perception train --config perception/yolo26_override
spar perception train-reader --config perception/yolo26_goal_crops
spar perception calib-click --stream <youtube_id>     # fallback tool
spar perception run --match <match_id>
spar perception run --event <name>
```

**Done when.** On held-out hand labels, mAP50 per class is reported for YOLO26 and RF-DETR. On the 20 cut matches, the goal-based fit succeeds on most frames with its error reported, and the rest fall back to clicks. Visible-half counts on held-out goal crops are reported as exact-match and mean absolute error per color. One match runs end to end and its QA video looks right.

### 6.4 `spar-state`

**Status.** Built: task state, score check, events, actions, strategy codes (`spar state run`).

**Changes (L19).**

- Build the summary task state from `field.parquet` and `tracks.parquet` (scene plugin `state.py:build_summary_state`), at each checkpoint.
- Score check reference is the overlay score in `outcome.json`. The check stays necessary but not sufficient. Report pass rates by match type and by overlay read confidence.
- Events from field readings (scene plugin `events.py`): a goal's visible halves go up while a robot of that alliance is within reach, so that is a place event. Counts going down is a remove event. A Toggle face change with a robot touching it is a flip event.
- Strategy codes read events and tracks as built.

**Done when.** The two-form scoring test passes. Twenty real matches have score check results, with the differences listed.

### 6.5 `spar-viz` (new, L20)

**Purpose.** What the reel shows, for every match: a QA video anyone can check at a glance.

| Module | Contents |
|---|---|
| `field2d.py` | Top-down field drawn from `scene.yaml`: tile grid, walls, Midfield, goals colored by kind with their current visible-half counts, Toggles by face. Robots as circles with heading arrows, short trails, agent IDs and team numbers |
| `overlay.py` | On the stream frame: the projected tile grid and field outline through the inverse homography, goal markers at their projected bases, robot boxes with IDs, and the frame's `rms_px` |
| `qa_video.py` | Side by side: the annotated stream and the 2D view, with the timer, the computed score and the overlay score. Written with OpenCV and FFmpeg to `$SPAR_DATA/qa/<episode_id>.mp4` |

It reads episode files only, so it can also draw simulated rollouts and search results later (`spar-sim/viz.py` can move here).

**CLI:** `spar viz episode <episode_id>` and `spar viz event <name>`.

**Done when.** A QA video is written for every episode, and a person can spot a bad calibration or an identity swap from it.

### 6.6 `spar-cli`: `spar grab` (new, L21)

```bash
spar grab https://www.youtube.com/watch?v=<id> --event <name>
spar grab --event <name>            # every source of an event
```

Runs sources, download, overlay, cut, perception, state and viz, in that order, skipping steps whose outputs already exist. It respects the cutoff guard, so a stream recorded after November 30, 2026 is downloaded and then stops until the list is sealed.

### 6.7 `spar-data`

**Status.** Built: catalog and start states. Still to do: converters (LeRobot 0.6 format v3.0, PettingZoo replay, then RLDS and OG-MARL as low priority) and publishing to the private Hugging Face dataset repo. Unchanged from V1.

### 6.8 `spar-gt`

Unchanged from V1. A raised side camera films scrimmages like a livestream. An overhead camera sees AprilTag 36h11 tags on every robot (OpenCV 5.0 `aruco` or pupil-apriltags). An LED flash syncs both cameras and the robot logs. Drivers can play assigned strategies. The side-camera video goes through `spar grab` like any stream, which gives real ground truth for every perception number.

### 6.9 `spar-sim`

**Status.** Built: JAX environment, timing fits, replay check, benchmark, PettingZoo wrapper, replay plot. Unchanged. Its timing fit will now read events from field readings.

### 6.10 `spar-learn`

Unchanged from V1: behavior cloning with the strategy code as input (L16), MAPPO in JaxMARL with a KL penalty to cloned play, the opponent pool, the multi-run search over KL weight, reward weights, opponent mix, robot limits and seed, the pyribs MAP-Elites archive with a bonus for empty regions, candidates, exploiters and export.

### 6.11 `spar-eval`

**Status.** Built: sealing, verifying, cutoff status. Still to do: statistics, score check sensitivity, simulator score error (L14), then the real-data metrics.

**Additions.** Overlay read accuracy (match name, teams, scores) against hand checks. Calibration error per stream (`rms_px`, and position error on scrimmage ground truth). Goal reader count error. Everything else as V1.

### 6.12 `render/`

Unchanged from V1 (Blender `bpy`, own environment, GPL-3.0, own scripts, not BlenderProc or Kubric). One addition: rendered labels now include the detector's box classes and goal crops with visible-half counts, so renders can train and test the same models.

### 6.13 `scenes/override` (L19 parts)

- `scene.yaml`: the `detector` block, `field.tile_m` and `field.tiles`, and the summary state arrays.
- `state.py`: `build_summary_state()` from field readings and tracks.
- `scoring.py`: score the summary form.
- `events.py`: events from field readings.
- Tests: the two-form scoring test, and summary state cases for Toggles that are touched, the Midfield tie and the autonomous bonus.

---

## 7. End-to-end run

```bash
# Once per event: list its YouTube links
$EDITOR configs/ingest/sources/<event>.yaml

# Everything for that event
spar grab --event <event>

# Look at the results
spar viz event <event>          # QA videos under $SPAR_DATA/qa/
spar ingest count

# Then, as in V1
spar data start-states --scene override
spar sim fit --scene override
spar learn bc --config learn/bc_override
spar learn search --multirun search=override_v1
spar eval seal --candidates ...
```

---

## 8. Interface to the physics repo and robots

Unchanged from V1. Files only, with `spar-schema` pinned at a git tag. SPAR sends `scene.yaml`, `robot_limits.yaml`, `start_states.parquet`, `strategy.json` and ONNX opponents. The physics repo returns rollouts in the episode format (`kind = simulated`) and ONNX hardware policies with a model card. Two cross-checks run in its CI: landmarks within 1 cm of `scene.yaml`, and event times compared with `spar-sim`'s fits. Hardware tests run in the 30 s VEX U autonomous period through the team's existing robot code.

---

## 9. Environments, tooling and CI

| Item | Choice | Change |
|---|---|---|
| Machine | Lab desktop: Ubuntu 24.04, 16 GB RTX 5070 Ti, shared with physics training | |
| Main Python | 3.12 | |
| Render Python | 3.11 (bpy 4.5 LTS) or 3.13 (bpy 5.2) | |
| PyTorch | CUDA 12.8 or newer (needed for Blackwell GPUs) | |
| Detector | Ultralytics YOLO26 (8.4.x or newer) in the main environment | Moved from the baselines extra to core |
| OCR | PaddleOCR 3.7 (Apache-2.0) for overlay text and plate numbers | New |
| Video | yt-dlp, FFmpeg | |
| Package manager | uv workspace, one lockfile | |
| CLI, configs | Typer, Hydra | |
| Labeling | CVAT or Label Studio (self-hosted, labels stay private). Roboflow is fine if its plan keeps the dataset private | Box labels only now |
| CI | GitHub Actions on CPU | Adds overlay reader tests on saved overlay crops, and a tiny detector smoke test with a stub model |

**GPU budget.** YOLO26 inference is far lighter than the teacher models, so a whole event can be grabbed overnight. Training the two YOLO26 models takes hours, not days. The physics simulator keeps priority when it needs the GPU.

---

## 10. Dependencies and licenses

| Tool | Version | License | Used in |
|---|---|---|---|
| ultralytics (YOLO26) | 8.4.x or newer | AGPL-3.0 | perception core (detector, goal crop reader) |
| paddleocr | 3.7.0 | Apache-2.0 | ingest (overlay), perception (plates) |
| yt-dlp | latest | Unlicense | ingest |
| opencv-python | 5.0 | Apache-2.0 | ingest, perception, viz, gt |
| trackers | 2.6.1 | Apache-2.0 | perception (ByteTrack, built) |
| supervision | 0.31 | MIT | perception, viz (drawing) |
| rfdetr | 1.11 | Apache-2.0 (Nano to Large) | perception, comparison |
| transformers (Grounding DINO, SAM 3) | 5.x | Apache-2.0, SAM License | optional pre-labeling |
| boxmot | 25.0 | AGPL-3.0 | tracker baselines |
| trackeval | 1.3.0 | MIT | eval |
| lerobot | 0.6.1 | Apache-2.0 | data |
| pettingzoo | 1.27.0 | MIT | data, sim |
| jaxmarl | 0.2.0 | Apache-2.0 | learn |
| ribs (pyribs) | 0.12.0 | MIT | learn |
| bpy | 4.5 LTS or 5.2 | GPL-3.0 | render only |
| isaaclab | 3.0.0 | BSD-3-Clause | physics repo only |

**License plan** (not legal advice, confirm with the university before the public release):

- The repo becomes **AGPL-3.0**, because Ultralytics is now in the core path. AGPL is compatible with the GPL-3.0 `render/` code.
- Released annotations and datasets: CC BY 4.0. Data is not code, so the AGPL does not cover it.
- If a permissive code license is ever needed, swap the detector for RF-DETR (Apache-2.0) behind `FrameDetections` and move Ultralytics back to an extra. Nothing else depends on Ultralytics.

---

## 11. Build plan

The old milestones (foundations by November 8, perception by November 29) have passed without real matches in the pipeline. This plan restarts on November 30 and keeps the deadline. The training data cutoff stays at November 30, 2026. It only decides which matches count as training, so pre-cutoff matches can be processed in December.

```mermaid
gantt
    title SPAR build plan, V2
    dateFormat YYYY-MM-DD
    axisFormat %b %d
    section Grab
    Sources, download, overlay, cut      :g1, 2026-11-30, 2026-12-06
    Labels (boxes, goal crops)           :g2, 2026-11-30, 2026-12-09
    section Perception
    YOLO26, goal calibration, QA video   :p1, 2026-12-03, 2026-12-13
    Reel parity on 20 matches            :milestone, m1, 2026-12-13, 0d
    Field readers, score check, events   :p2, 2026-12-07, 2026-12-20
    Grab all pre-cutoff matches          :p3, 2026-12-14, 2026-12-23
    section Ground truth and renders
    Scrimmage ground truth               :t1, 2026-12-07, 2026-12-20
    Rendering (error measurement)        :r1, 2026-12-07, 2027-01-03
    section Learning
    Cloning, RL, search, exploiters      :l1, 2026-12-14, 2027-01-10
    Seal candidate list                  :milestone, s1, 2027-01-10, 0d
    section Tests and paper
    Outside and robot tests              :x1, 2027-01-11, 2027-01-24
    Paper writing                        :w1, 2027-01-04, 2027-02-01
    Submission                           :milestone, sub, 2027-02-01, 0d
```

| Milestone | Date | Done when |
|---|---|---|
| Grab | Dec 6 | Source lists for at least 2 events. 20 matches cut from the overlay with no typed times. Read rates reported |
| Reel parity | Dec 13 | YOLO26 trained. Goal-based calibration and tracking on the 20 matches. A QA video for each, with the grid on the tile seams and robots followed in the 2D view |
| Field state | Dec 20 | Goal and Toggle readers. Score check against the overlay on the 20 matches. Events and strategy codes. Coder study started |
| Mining | Dec 23 | `spar grab` over every streamed pre-cutoff match found. Counts by program. Score check pass rates |
| Ground truth | Dec 20 | One scrimmage session through `spar grab` with overhead tracks, if the team can meet before the break |
| Search | Jan 10 | Simulator fitted, cloned styles, multi-run search and exploiters done. Candidate list sealed |
| Tests | Jan 24 | Novelty test on post-cutoff matches, scrimmage tests, VEX U autonomous tests, Push Back retrospective |
| Submission | Feb 1 | Paper submitted |

**First week (Nov 30 to Dec 6)**

- [ ] Leo: confirm the switch to YOLO26 and AGPL-3.0, and update README rule 4 and the task list (section 0)
- [ ] Leo: list YouTube links for 2 to 3 events with good fixed-camera streams, including a VEX U event if one exists
- [ ] Evan: E1 and E2 with YouTube sources, then E8 (overlay layout and reader) and E3 (overlay-driven cut)
- [ ] Evan: set up the labeling tool and start E4 with the new box classes
- [ ] Leo: L18 goal-based calibration on the 8 screenshots in `tests/fixtures/frames/`, using hand-drawn goal boxes until the detector exists
- [ ] Leo or Evan: L20 `spar-viz` grid overlay and 2D view on synthetic episodes, so it's ready for the first real match

---

## 12. Open items

| Item | Owner | Why it matters |
|---|---|---|
| Confirm YOLO26 and the AGPL-3.0 license, or keep Apache-2.0 with RF-DETR | Leo | Decides rule 4 and the detector |
| YouTube links per event, and which streams show one fixed camera per field | Leo | Input to everything |
| Labeling tool (CVAT, Label Studio or a private Roboflow workspace) | Evan | E4 |
| Field frame x direction agreed with the physics repo (proposed: toward the blue Alliance Station) | Leo | Every position |
| Robot top speed and carry capacity for `robot_limits.yaml` | Leo | The episode writer refuses scenes with TODO values |
| Whether the team can scrimmage before the holiday break, and the overhead camera mount | Leo | Ground truth |
| Robot log format, Push Back MARL pipeline location, experiment tracker, team CAD meshes | Leo | `spar-gt`, baselines, `render/` |
| Whether the vrc.ai project has published anything | Leo | Cite it as related work if so |

The "Values still to fill in" list in the README still applies to everything not listed here.

---

## 13. Glossary

| Term | Meaning |
|---|---|
| Override | The 2026 to 2027 VEX game used as the test case. Robots score Pins and Cups on goals, flip Toggles and park in the Midfield |
| V5RC | VEX V5 Robotics Competition (middle and high school). Each alliance is two teams with one robot each. 15 s autonomous, 1:45 driver |
| VEX U | University program, our team's program. Each alliance is one team with a 15 in and a 24 in robot. 30 s autonomous, 90 s driver |
| Alliance | Red or blue side of a match. Two robots each |
| Plate | The red or blue license plate on each robot that shows its alliance and team number |
| Overlay | The graphics the tournament software draws on the stream: timer, period, match name, team numbers, scores |
| Goal | One of nine places to score. Four are alliance-colored, five are neutral (one tall, in the Midfield) |
| Pin, Pin half | Main scoring object. Each half is red, blue or yellow. A visible red or blue half scores 5, a visible yellow half scores 10 for its owner |
| Cup | Nests with Pins to build stacks. One clear half and one gray half that hides the Pin half inside it |
| Toggle | One per quadrant, on the wall. Its face color decides who owns the yellow halves on that quadrant's goals |
| Midfield | Center region. Robots ending there score 8, and the alliance with more robots there owns the Midfield goal's yellow halves |
| Homography | A 3 × 3 matrix that maps image pixels to positions on the floor plane. Fit from 4 or more known floor points |
| Grid overlay | The 6 × 6 tile grid drawn back onto the video through the homography. If it sits on the real tile seams, the calibration is right |
| Field readers | The goal reader (visible Pin halves per goal) and the Toggle reader (face color) |
| Summary task state | The lighter task state filled from field readers, enough to compute the score |
| Scene spec | `scene.yaml` plus its plugins: everything game-specific |
| Episode | One match (or render, scrimmage, simulated rollout) in the layered format |
| Score check | Comparing the score computed from the rebuilt state with the overlay's final score |
| Strategy code | Five-field readable summary of what an alliance tried to do in a match |
| Cutoff | November 30, 2026. Training uses only matches before it |
| Sealing | Freezing and publicly hashing the candidate list before any post-cutoff footage is processed |
| Physics repo | The separate Isaac Lab repo that trains the policy for our real robots |

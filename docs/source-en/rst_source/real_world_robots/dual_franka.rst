Dual-Arm Franka
===============

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/dual-franka-deploy.jpg
   :alt: Two Franka arms and a camera mounted around a shared workbench
   :figclass: rpent-robot-figure
   :align: center

   Dual-Franka system for real-world experiments.

RPent controls a two-node dual-Franka setup through an RLinf
``RealWorldEnv`` worker. Watch the :doc:`task demos <../real_world_demos/franka>`.

Install
-------

Install RPent on both Linux control nodes with matching code, Python, Ray and
RLinf versions. Nodes running VLA or SAM3 locally need an NVIDIA GPU.
Install the Dual Franka environment with ``--robot dual_franka``; it includes
both Franka arms, local SAM3, and their dependencies:

.. code-block:: bash

   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv tool install ./cli
   rpent install --robot dual_franka --venv .venv-dual-franka-real
   source .venv-dual-franka-real/bin/activate

For China mirrors, add ``--use-mirror`` to ``rpent install`` (see
:doc:`../get_started/installation` for mirror and CUDA backend options). Note
that ``--use-mirror`` accelerates PyPI, Python downloads, and GitHub clones,
but does not rewrite direct GitHub release wheel URLs such as
``franky-control``; you may still need proxy access for that wheel.

Check libfranka compatibility with the robot firmware before connecting.
The calibration state reader also needs libfranka development files; see the
calibration steps below.

Run subsequent commands from the repository root in this environment. In a new
terminal, activate ``.venv-dual-franka-real`` and set the required model variables
again.

Download SAM3 weights on the environment node if local segmentation is needed:

.. code-block:: bash

   uv pip install modelscope
   modelscope download --model facebook/sam3 sam3.pt \
     --local_dir ./checkpoints/sam3
   export SAM3_CHECKPOINT_PATH="$PWD/checkpoints/sam3/sam3.pt"

Without this variable or ``--sam3-endpoint``, segmentation is unavailable;
installing the environment alone does not download weights. VLA checkpoints are
configured in :ref:`dual-franka-vla`.

Safety
------

.. warning::

   Keep an operator at the hardware emergency stop (E-stop) throughout
   calibration, manual skill tests, VLA console rollouts, and task execution.
   Calibration requires manually moving the right arm, and software interrupts
   such as ``Ctrl+C`` or the ``STOP`` file are **not** hardware emergency stops
   and may allow an in-flight RPC to finish. Before moving either arm or
   enabling motion, confirm both arms' workspaces and reset paths are clear and
   validate with small displacements first. After an E-stop or uncertain
   execution state, inspect the physical scene, recover the robot controllers,
   and restart the session before issuing new motion commands.

Calibration
-----------

Both ``base_camera`` and ``d455_camera`` must be calibrated against the
**right-arm base**. Use the bundled Dual-Franka calibration tools or ROS
`easy_handeye <https://github.com/IFL-CAMP/easy_handeye>`_; both export YAML.
Wrist cameras are observation-only in the default configuration. To use a
wrist RGBD camera for projection, configure its calibration and projection view
as described below.

The collector uses RealSense RGB images and accepts zero distortion coefficients
or nonzero ``distortion.brown_conrady`` coefficients. Other nonzero distortion
models are rejected.

**1. Prepare the environment**

Use the installed environment from the RPent repository root on the camera node.
To install calibration dependencies separately, create a dedicated environment:

.. code-block:: bash

   uv venv .venv-calibration
   source .venv-calibration/bin/activate
   uv pip install -r robots/dual_franka/calibration/requirements.txt pyrealsense2

On the right-arm control node, first follow the `official libfranka installation
guide <https://frankarobotics.github.io/docs/doc/libfranka/README.html#quick-install>`_
to install a firmware-compatible development library, including headers and CMake
configuration. Then compile the state reader:

.. code-block:: bash

   cmake -S robots/dual_franka/calibration -B robots/dual_franka/calibration/build \
     -DCMAKE_PREFIX_PATH=/absolute/path/to/libfranka/install
   cmake --build robots/dual_franka/calibration/build --parallel

The build produces ``robots/dual_franka/calibration/build/read_franka_state``.
Calibration uses it to read robot state without moving the arm.

* Local reader: omit ``--ssh-host`` when the reader and collector run on the same node.
* Remote reader: use ``--ssh-host`` to select the reader's node and configure
  passwordless SSH login first.

Replace the camera serials, robot IP and reader path below with your actual values.

**2. Start the camera and collect samples**

Close programs using the cameras, then start the service:

.. code-block:: bash

   python robots/dual_franka/calibration/raw_camera_service.py \
     --base-serial BASE_SERIAL --d455-serial D455_SERIAL

Attach the ChArUco board rigidly to the right end effector and keep the camera
stationary. Defaults are 6×8 squares, 25 mm square length, 18 mm marker length,
DICT_4X4_100, and a non-legacy layout. Configure other boards with
``--squares-x``, ``--squares-y``, ``--square-m``, ``--marker-m``, and
``--dictionary``; lengths are in meters.
Measure the printed square size and ensure it matches the configuration.

In another terminal on the same camera node, activate the chosen environment:

.. code-block:: bash

   python robots/dual_franka/calibration/base_handeye_collect.py \
     --arm right --camera-serial BASE_SERIAL \
     --camera-url http://127.0.0.1:8765/raw/base \
     --ssh-host robot-right \
     --reader /absolute/path/to/read_franka_state --robot-ip ROBOT_IP \
     --output robots/dual_franka/calibration/sessions/base-to-right

Open ``http://127.0.0.1:8767`` and collect samples:

1. Confirm the arm is Idle and free of errors. Move the right arm manually,
   release the guidance button, wait until stationary, then click ``Capture pose``.
2. Collect 20–30 different positions and orientations, with rotations about
   multiple axes. Fitting requires at least 10 samples.
3. Use ``Preview`` to inspect samples and ``Exclude`` to remove unsuitable ones.
   Run the solver again after changing the samples.
4. Press ``Ctrl+C`` when finished. To recollect, use a new ``--output`` directory.

To view the page on your own computer, forward the port first, then open the
address above:

.. code-block:: bash

   ssh -L 8767:127.0.0.1:8767 CAMERA_HOST

For D455, reuse the collection command with serial ``D455_SERIAL``, URL
``http://127.0.0.1:8765/raw/d455``, and ``--output`` set to
``robots/dual_franka/calibration/sessions/d455-to-right``.

**3. Fit and export**

.. code-block:: bash

   python robots/dual_franka/calibration/solve_base_handeye.py \
     robots/dual_franka/calibration/sessions/base-to-right --arm right
   python robots/dual_franka/calibration/export_dual_franka.py \
     robots/dual_franka/calibration/sessions/base-to-right/base_camera_extrinsic_candidate.json \
     --output robots/dual_franka/calibration/exports/base_to_right.yaml

For D455, use ``d455-to-right`` and ``d455_to_right.yaml`` instead. Inspect
``quality_report.json`` and validate the candidate against independent physical
measurements. Successful fitting or YAML export does not establish accuracy.
Export does not overwrite existing files.
When exporting a recalculated result, choose a new output filename, such as
``robots/dual_franka/calibration/exports/base_to_right_v2.yaml``. Validate it before updating
``perception.calibration`` to use the new file.

**4. Configure RPent**

List the independently validated YAMLs in your robot configuration:

.. code-block:: yaml

   perception:
     calibration:
       base_camera: /absolute/path/to/base_to_right.yaml
       d455_camera: /absolute/path/to/d455_to_right.yaml

Load this configuration with ``--robot-config`` below. Preserve and verify
``perception.base_frames`` and localization bounds; these tools do not calibrate
the relationship between the two arm bases.

Wrist projection is optional. Uncomment the wrist entries under
``perception.calibration`` and ``perception.projection_views`` in the example
configuration, and configure RGBD cameras with aligned depth and color intrinsics.
Each wrist calibration YAML needs ``arm: left`` or ``arm: right`` at the top
level, ``parameters.eye_on_hand: true``, and
``parameters.robot_effector_frame: left_ee_O_T_EE`` or ``right_ee_O_T_EE``.
Its ``transformation`` maps camera coordinates into that end-effector frame.
RPent combines it with the selected snapshot's end-effector pose and, for poses
in ``left_base``, the configured base-frame transform, to produce ``right_base``
points. Snapshot TCP poses must represent O_T_EE and declare their base frame.
The default Lumos observation cameras are not automatically enabled for RGBD
projection; selecting a wrist anchor requires this configuration.

After calibration, stop all camera services, collectors, and robot-state readers
started for calibration before starting RPent.

Robot Configuration
-------------------

If calibration used a separate Python environment, reactivate RPent's
``.venv-dual-franka-real`` before running the following commands.

Review and edit the checked-in development defaults before enabling motion:

* ``robots/dual_franka/config/example.yaml`` contains the machine identity (both
	robot IPs, camera serials/types, gripper connections), workspace geometry
	(target poses and safety limits), the easy_handeye YAML mapping (see
	Calibration), and perception localization bounds + base-frame transform. It
	sets ``realtime_config: ignore``; use ``enforce`` on a PREEMPT_RT kernel to
	refuse non-real-time operation.

RPent translates this robot-focused schema into the internal two-node RLinf
cluster and environment objects. To use a different file, pass
``--robot-config /path/to/robot_config.yaml``.

The example configuration uses the cameras as follows:

* ``base``, ``left_wrist`` and ``right_wrist`` provide RGB images for scene observation.
* ``d455`` provides RGB and aligned depth images to convert selected pixels into
  3D coordinates. Back-projection requires valid calibration for this camera.

``perception.projection_views`` selects the views used for back-projection; it
does not enable depth capture. Use ``d455`` with the example configuration.

``rotate_delta`` changes the end-effector orientation while trying to maintain
its starting position. ``rotation_hold.max_drift_m`` sets the allowed position
drift during rotation, defaulting to ``0.10`` m (10 cm). Exceeding this limit
aborts the call with an error.

Task Selection
--------------

The main example uses task ``2``. On first connection, use task ``0`` to check
small translations, rotations and gripper actions with the planner.
If you run ``--task-id 0`` without ``--am-endpoint``, RPent skips VLA startup.
You can omit the VLA checkpoint settings and ``--no-am``.

.. list-table::
   :header-rows: 1

   * - ID
     - Task
     - VLA use
   * - 0
     - Planner-guided primitive checks
     - Prohibited
   * - 1
     - Dirty/clean sorting of bowls and plates, with cup and utensils
     - Required
   * - 2
     - Dirty/clean sorting of bowls, plates, and two cups; no utensils
     - Optional
   * - 528
     - Turn one layer of a Rubik's Cube by 90°
     - Unused

.. note::

   Task IDs select tasks in launch commands; sorting tasks use their names for
   recipe and memory identifiers. Keep IDs and names associated with the same task when
   editing definitions. Do not reorder IDs or reuse names for different tasks.

In task ``1``, an egg tart or foil tray inside a bowl or on a plate marks it as
dirty. Dirty bowls and plates go into the metal basket; clean bowls and plates,
and the cup, go into the cardboard box. The chopsticks and spoon go inside the cup.

In task ``2``, chicken nuggets inside a bowl, or an egg-tart foil tray in a cup
or on a plate, mark it as dirty. Dirty objects go into the metal basket; clean
objects go into the cardboard box. There are no utensils.

For tasks ``1`` and ``2``, RPent starts a local VLA service by default.
Use ``--am-endpoint`` to connect to an existing service. Both tasks offer
``vla_right_grasp``, ``vla_handoff`` and ``vla_left_place`` with VLA enabled.
Task ``2`` also supports direct control.

Plan a Cube Turn
~~~~~~~~~~~~~~~~

Task ``528`` plans one quarter turn per run and defaults to offline mode.
Print a synthetic trajectory as JSON without a planner, API key or robot connection.

.. code-block:: bash

   python -m robots.dual_franka.cube --move U

For a :doc:`configured planner <../guides/configure_planner>`, append your planner and model options to
``rpent --robot dual_franka --task-id 528 --cube-mode offline --cube-move U``.

Use ``--move`` with the standalone command and ``--cube-move`` with ``rpent``.
Choose ``U`` (top, +Z) or ``R`` (right, −Y) for a clockwise turn viewed from outside the face.
Use ``"U'"`` or ``"R'"`` to reverse the turn. The default cube edge length is 0.055 m.

Both ``--cube-mode preview`` and ``--cube-mode execute`` require an existing ``native-pose-v2``
dual FR3 service with Robotiq 2F-85 feedback. Set ``--env-endpoint`` to its local HTTP address
(127.0.0.1 or localhost) and ``--robot-config`` to the deployed rig file.
Set ``--cube-edge-m`` to the measured side length in metres. Keep the front face toward −X.
Hold the lower left part from +Y with the left gripper closing along X. The left
controller holds this pose during execution.

Without ``--cube-center-m``, the task uses the base and wrist RGB-D cameras. Configure
aligned metric depth, camera serials, intrinsics and hand-eye calibration in the rig.
The task uses the left pad to narrow the search, segments coloured tiles, then
fits the cube in each usable view. White or occluded faces can reduce coverage.
The default ``rpent`` estimator (``--cube-vision rgbd``) fits a box to depth and
silhouette. For ``--cube-vision foundationpose``, install
`FoundationPose <https://github.com/NVlabs/FoundationPose>`_ with its
`pretrained weights <https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i>`_
and set ``FOUNDATIONPOSE_DIR`` to the checkout. Set ``FOUNDATIONPOSE_PYTHON``
to the CUDA environment's Python executable if you installed it separately.

The workstation launcher uses FoundationPose for camera runs. Set ``CUBE_RIG`` to
your calibrated rig file and ``CUBE_ENDPOINT`` to the local service. It expects
``.venv-franka`` and defaults to a 55 mm cube. Override the size with ``CUBE_EDGE_M``.
Both commands below are read-only and require no planner credentials.

.. code-block:: bash

   bash run_cube.sh locate
   bash run_cube.sh preview U

If the left arm holds the cube in a pose other than its reset pose, set
``cube.left_hold_q_rad`` in the rig file to the seven joint angles measured
in that pose (J1–J7, in radians). Set ``cube.max_hold_drift_rad`` to the maximum
Euclidean distance in radians between the current and reference joint vectors.
The reset target ``workspace.joint_reset_qpos`` stays unchanged.

Task 528 checks this distance before each stage and after each motion step.
The ``locate`` output shows the result in ``left_hold`` and the original RPC
report in ``joint_health``.

FoundationPose registers the first capture, then projects the last accepted
pose into each current camera frame for tracking. A median rendered depth
error above 4 mm triggers registration again. The estimator excludes views
with fewer than 180 mask pixels or a depth error of 18 mm or more. It weights
the remaining views by range, depth error and mask area, then removes centres
35 mm or more from the highest-weight estimate. The Franka adapter also
checks the fit against the depth surface and silhouette.

Inspect the per-camera estimates, rejected views and blockers in ``locate``.
Planning requires at least two views whose orientations agree within 5° after
accounting for cube symmetry. With FoundationPose, each view must agree with
the measured left grip within 5°. The planner checks both grips and the entire
turn against each contributing pose and the fused pose. The right pad midpoint
must stay within 8 mm of each estimated turn axis. The camera centre spread
alone does not determine whether the grip fits.

Use ``CUBE_VISION=rgbd bash run_cube.sh locate`` for the CPU fit. This backend
requires centres within 4 mm of each other and orientations within 5° of the
base axes. Each contributing calibration file reports its
``calibration_status`` for diagnostics; it does not block motion.

The planner uses the measured cube frame to check both grips. In ``locate``,
``left_pad_offset_cube_m`` gives the left pad midpoint relative to the cube
centre along the cube axes. For the right approach and turn, the planner
limits the rotation from the nominal frame to 2° in total. The plan records
the observed and applied rotations in ``cube_rotation_xyzw`` and
``compensated_rotation_xyzw``. The outward normal in ``turn_axis_right_base``
is the corrected local +Z for U or −Y for R.

The launcher enables ``--cube-auto-grasp``. Start with the right hand fully open
and clear of the cube. Preview checks both arms and plans the approach, closure
and turn without sending commands. For execution, ``bash run_cube.sh execute U``
uses the configured Claude planner and asks separately before approach,
closure and turning. A failed check stops the run without releasing or resetting
either arm. After each approval the task compares the new camera pose with both
the initial and previous measurements, before limiting the correction. It stops
if either difference exceeds 2 mm or 0.025 rad. It checks the approved approach
endpoint again before closing and plans all 18 turn steps from the last capture
and measured grip. It checks arm and gripper feedback at each step without
updating the axis during the turn. Inspect the actual turn before reporting success.

For a pre-gripped turn, omit ``--cube-auto-grasp`` from the ``rpent`` command.
Grip the top layer from +Z for U or the right layer from −Y for R. You can
supply a measured centre in metres in ``right_base`` with ``--cube-center-m X Y Z``
instead of using the cameras. This mode assumes the cube axes align with the
base axes and applies no visual correction.

.. warning::

   Verify calibration, limits, emergency stop and clearance along the entire
   path before motion. The task does not check full-arm collisions or solve
   the cube. Keep the workspace clear and supervise each stage.

.. _dual-franka-vla:

.. _vla-grasp-demo:

VLA Configuration
-----------------

``PI05_CHECKPOINT_PATH`` points to the trained Pi0.5 checkpoint, while
``DUAL_FRANKA_REPO_ID`` is the dataset ID used to locate matching normalization
statistics.

The environment variables correspond to ``--am-checkpoint`` and
``--pi05-repo-id``. The repo ID is the relative directory containing the matching
normalization statistics, not the model download repository name. The checkpoint
must contain:

.. code-block:: text

   actor/model_state_dict/full_weights.pt
   <DUAL_FRANKA_REPO_ID>/norm_stats.json

**Pretrained checkpoint**

Download the `dual-Franka clean-desk checkpoint
<https://huggingface.co/RLinf/RLinf-Pi05-RealWorld-DualFranka-Clean_Desk>`_
from Hugging Face. It supplies the VLA skills; the RPent planner makes the
dirty/clean sorting decisions.

.. code-block:: bash

   uv pip install huggingface_hub
   hf download RLinf/RLinf-Pi05-RealWorld-DualFranka-Clean_Desk \
     --revision 4f43adc723dfe98fae806a131ad61999e1f95e4f \
     --local-dir ./models/pi05-dualfranka-clean-desk

   export PI05_CHECKPOINT_PATH="$PWD/models/pi05-dualfranka-clean-desk"
   export DUAL_FRANKA_REPO_ID=id_0

This checkpoint includes ``id_0/norm_stats.json``. Keep it with the downloaded
weights and use ``id_0`` as shown above.

.. warning::

	This checkpoint is trained only on our in-house test environment (robot
	poses, cameras, workspace layout, and objects), so it is expected to
	generalize poorly to a different setup. To deploy on your own rig, collect
	demonstrations and fine-tune your own checkpoint with RLinf by following the
	`RLinf dual-Franka guide
	<https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/dual_franka.html>`_
	(collect GELLO demos, convert to tcp_rot6d, run SFT, then deploy).

.. _dual-franka-codex-isolation:

Codex Configuration
-------------------

Before using Codex, configure separate runtime directories and log in by following
:ref:`planner-codex-isolation`.

Start the Two-node Ray Cluster
------------------------------

Activate the installed ``.venv-dual-franka-real`` on each node before starting Ray. The default
two-node placement is:

* Node ``0`` is the Ray head: it runs RPent, the environment worker, the
  **left** arm/gripper controller, the base camera and the left wrist camera.
  RPent opens the additional D455 locally here. Local VLA and SAM3 services
  also run here when configured.
* Node ``1`` is a Ray worker: it runs the **right** arm/gripper controller and
  its right wrist camera. It needs the installed environment and Ray, but no
  separate RPent runner.

RLinf creates camera handles on the configured nodes; it does not search other
nodes for a relocated USB camera. Connect each wrist camera to its arm's control
node and edit the configured type/serial for the actual device.

.. warning::

   Set ``RLINF_NODE_RANK`` before starting Ray on each controller node.

Node ``0``:

.. code-block:: bash

   export RLINF_NODE_RANK=0
   ray stop --force
   ray start --head --port=6379 --node-ip-address=HEAD_IP

Node ``1``:

.. code-block:: bash

   export RLINF_NODE_RANK=1
   ray stop --force
   ray start --address=HEAD_IP:6379 --node-ip-address=WORKER_IP

Manual Skill Testing
--------------------

List the available skills, then inspect the parameters and types accepted by a
skill. From the repository root:

.. code-block:: bash

   python robots/dual_franka/dual_franka_manual_call.py --list-primitives
   python robots/dual_franka/dual_franka_manual_call.py --schema vla_right_grasp

Without service addresses, the script starts and connects to the required
services automatically; no port selection is needed. It stops only the services
it started when it exits. Supply ``--env-endpoint``, ``--am-endpoint`` or
``--sam3-endpoint`` to reuse an existing service. Attaching to an existing Env
does not reset it. With a newly started Env, a manual action first requests
scene confirmation and performs one reset. An explicit manual ``reset`` also
waits for confirmation. Listing tools and printing schemas never starts services.

For example, check the schema before running a small left-arm translation:

.. code-block:: bash

   python robots/dual_franka/dual_franka_manual_call.py --schema move_delta
   python robots/dual_franka/dual_franka_manual_call.py \
     --primitive move_delta --params '{"arm":"left","delta_xyz":[0.01,0,0]}' \
     --robot-config robots/dual_franka/config/example.yaml

Use ``--primitive NAME --params JSON`` to call a tool; manual calls do not select
a task ID. The example config already sets ``vla.instruction`` for the clean-desk
policy. Change it for a different checkpoint, or override it with
``--instruction``. This setting applies only to manual calls; task runners still
use their registered task instructions. ``prompt`` inside ``--params`` records
the skill intent and does not replace the policy instruction.

With the VLA checkpoint and normalization variables set, run one grasp skill:

.. code-block:: bash

   python robots/dual_franka/dual_franka_manual_call.py \
     --primitive vla_right_grasp \
     --params '{"prompt":"grasp the bowl","max_chunks":1}' \
     --robot-config robots/dual_franka/config/example.yaml

VLA Diagnostic Console
~~~~~~~~~~~~~~~~~~~~~~

The console runs VLA independently of the agent and registered tasks. The policy
instruction comes from ``vla.instruction`` in the robot config, unless overridden
with ``--instruction``. Run it from a source checkout; it starts Env and VLA
services as needed, without SAM3.

.. code-block:: bash

   python -m tests.e2e_tests.dual_franka.dual_franka_vla \
     --robot-config robots/dual_franka/config/example.yaml

Once the console starts, enter:

* ``run N``: predict and execute N action chunks (sequences produced by the model
  in one prediction). Omit N for continuous rollout without skill-boundary stops.
* ``reset``: reset both arms in the same environment after the operator replies
  ``done``. Replying ``abort`` cancels the reset.
* ``quit``: exit the console.

Startup does not reset the arms. During rollout, press ``Ctrl+C`` or create the
``STOP`` file in the log directory to stop. An in-flight RPC may still finish;
this is not a hardware emergency stop. Inputs and predictions are saved as
JSON/NPZ. If execution state is uncertain, check the physical scene and restart.

The action chunk length is read from the VLA server, or can be set explicitly
with ``--expected-action-steps``.

Run a Task
----------

Complete calibration, robot configuration and Ray startup, then configure the
planner using :doc:`../guides/configure_planner`. Before using Codex, complete
:ref:`planner-codex-isolation`.

For the task ``2`` example below, set the checkpoint and normalization
variables described above. RPent starts the environment and VLA services
locally. Use ``--task-id`` to select another task.

.. code-block:: bash

   rpent --robot dual_franka --task-id 2 \
     --planner codex --model gpt-6-astra --reasoning-effort xhigh \
     --robot-config robots/dual_franka/config/example.yaml \
     --memory-profile local --memory-dir ./memory/dual_franka

To run task ``2`` without loading an action model, replace the memory options
on the last line with ``--policy-mode code --no-am``. See :ref:`code-as-policy-no-am`.

Connection initializes controllers and grippers without resetting robot posture.
The agent first calls ``request_scene_reset``: secure held objects, restore the
tabletop and check both reset paths, then answer ``done`` to allow reset and a
fresh observation. Motion remains blocked if confirmation or reset fails. Each
new run/session needs its own confirmation.

In evaluation mode, reply ``success`` or ``failure`` to ``request_operator_verdict``
to let the agent finish. If you reply ``continue``, RPent clears any previous
verdict. The agent resumes the same attempt and must ask for a new verdict
before finishing.

The example uses Codex, ``gpt-6-astra`` and ``xhigh`` reasoning. Claude Code is
also available: replace the planner/model options with
``--planner claude_code --model claude-opus-4-8``. See
:doc:`../guides/configure_planner` for model and reasoning settings.

Append options to this same command as needed:

* ``--explore`` explores and accumulates task memory, as described below.
* ``--explore --tui`` accepts terminal feedback during exploration;
  ordinary tasks do not support ``--tui`` on its own.
* ``--dashboard`` accepts tasks, messages and confirmations in the web input.
  If you omit ``--task-id``, the Dashboard starts or connects to the shared
  VLA service by default before you select a task.
  Add ``--explore`` for exploration. Do not combine it with ``--tui``.
  See :doc:`../guides/dashboard` for interface controls.

View Results
------------

Use a new ``--output-dir`` for each run. Inspect:

* ``transcript_*.json`` for planner messages, tool calls and the finish result.
* ``run.log`` and component ``*_server.log`` files for runtime/startup errors.
* ``states.json`` and its referenced image, depth and robot-state artifacts for
  the evidence after each step.
* ``operator_events.json`` for reset confirmations and human verdicts.

Exploration keeps per-session state and operator records under
``sessions/session_<NNN>/``. Physical task success comes from the operator's
verdict, not a successful RPC or the planner's own ``finish`` text. See
:ref:`run-output-files` for the common output layout.

Tools and Artifacts
-------------------

The extension exposes ``view_env_state``, ``view_camera_meta``, ``move_delta``,
``rotate_delta``, ``open_gripper``, ``close_gripper``, and ``vla_right_grasp`` / ``vla_handoff`` / ``vla_left_place``. Each
analytic motion selects exactly one arm, ``left`` or ``right``. Mutating tools
capture per-arm state and synchronized left-wrist, base, and right-wrist images
in ``states.json`` and the per-step image and depth files.

Attended Exploration
--------------------

Append ``--explore`` to a task command to enable exploration. Set attempts per planner session
with ``--explore-attempts-per-session`` and session count with
``--explore-sessions``. Add ``--tui`` for terminal input or
``--dashboard`` for web interaction.

Each planner session begins with ``request_scene_reset``. Secure held objects,
restore the scene and reply ``done``. A successful reset and camera/state capture
start an attempt; a failed reset keeps motion blocked.
``--explore-attempts-per-session`` limits attempts within each session.
External ``--env-endpoint`` servers must advertise ``explicit_reset_only=True``
for both ordinary and exploration runs.

``request_operator_verdict`` asks for ``success``, ``failure``, ``continue`` or
``abort``, with optional notes. Its success/failure reply judges the current
attempt; ``continue`` resumes it and ``abort`` stops exploration. Further motion
clears the previous verdict. Closing terminal input also stops exploration.

With Codex/Claude and ``--tui``, use the displayed request ID, for example
``/operator <request-id> done`` or ``/operator <request-id> success object lifted``.
Other messages go to the agent. Without ``--tui``, answer the prompt
directly. With ``--dashboard``, use the commands below in the Dashboard message input.

Records and Memory
~~~~~~~~~~~~~~~~~~

Find camera and robot state in ``sessions/session_<NNN>/``, attempt boundaries in
``exploration.json`` and human feedback in ``operator_events.json``.
Failed attempts are retained; working notes are in
``<memory-dir>/_internal/inbox/<recipe_tag>/wip/``.

Memory merging is enabled by default. Normal completion merges valid ``global``
and ``task-family`` drafts, including lessons from failed attempts. Success also
saves a complete audit/recipe pair under ``task-specific``.
Use ``--no-auto-merge-memory`` to keep records without merging. Errors, aborts,
task replacement and Dashboard Session shutdown prevent merging. See
:doc:`../guides/memory` for the memory layout.

Exploration Commands
~~~~~~~~~~~~~~~~~~~~

In Codex/Claude terminal interaction (``--explore --tui``) or Dashboard
exploration, use:

* ``/success`` or ``/failure`` to end the task, rather than only judge an attempt.
  Success requires a confirmed reset. In the terminal, failure can end the task
  before the first reset; in Dashboard, answer a pending reset with ``/done`` or
  ``/abort`` first.
* ``/done`` to confirm a pending scene-reset request.
* ``/continue`` to answer a pending verdict and resume the attempt.
* ``/abort`` to stop the task, even if a camera is unavailable.

Enter each command on its own. Bare words such as ``success`` and ``failure``
are ordinary agent messages. Already-issued robot actions or RPCs may need to
return before the task can end; these commands are not an emergency stop.

Flash Replay
------------

Dual Franka uses the shared :ref:`Franka Flash workflow <franka-flash>`.
The example below uses task ``0``; for another task, change the ID in both the
generation and replay arguments. Generate with ``--robot dual_franka --task dual_franka_t0`` and replay with
``--robot dual_franka --planner flash --task-id 0``. Use a dual-arm plan and
robot configuration. Translation annotations name ``base``, ``d455``,
``left_wrist`` or ``right_wrist`` with depth and valid calibration.
Primitive moves specify ``arm: left`` or ``arm: right``; left-arm workspace
checks convert the shared right-base target into the left-base frame.

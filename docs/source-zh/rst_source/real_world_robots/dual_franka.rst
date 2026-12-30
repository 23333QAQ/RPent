双臂 Franka
=============

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/dual-franka-deploy.jpg
   :alt: 安装在同一工作台旁的两台 Franka 机械臂与相机
   :figclass: rpent-robot-figure
   :align: center

   用于真机实验的双臂 Franka 系统。

RPent 通过 RLinf ``RealWorldEnv`` worker 控制双节点双臂 Franka 系统。任务视频见 :doc:`双臂 Franka 演示 <../real_world_demos/franka>`。

安装
----

在两台 Linux 控制节点分别安装 RPent，保持代码、Python、Ray 和 RLinf 版本一致。本地运行 VLA 或 SAM3 的节点需要 NVIDIA GPU。用 ``--robot dual_franka`` 创建 ``.venv-dual-franka-real`` 环境，其中包含双臂 Franka 和本地 SAM3：

.. code-block:: bash

   git clone https://github.com/RLinf/RPent rpent && cd rpent
   uv tool install ./cli
   rpent install --robot dual_franka --venv .venv-dual-franka-real
   source .venv-dual-franka-real/bin/activate

国内网络可在 ``rpent install`` 后加 ``--use-mirror``\ （更多镜像与 CUDA 后端选项见 :doc:`../get_started/installation`）。注意 ``--use-mirror`` 仅加速 PyPI、Python 下载和 GitHub 克隆，不会改写 ``franky-control`` 等直链 GitHub Release wheel URL，下载该 wheel 时仍可能需要代理访问。

连接机械臂前，请核对 libfranka 与机器人固件的兼容性。标定状态读取程序还需要 libfranka 开发库，见下文的标定步骤。

后续命令在仓库根目录和该环境中执行。新开终端时，重新激活 ``.venv-dual-franka-real`` 并设置所需的模型环境变量。

需要本地分割时，在环境节点下载 SAM3 权重：

.. code-block:: bash

   uv pip install modelscope
   modelscope download --model facebook/sam3 sam3.pt \
     --local_dir ./checkpoints/sam3
   export SAM3_CHECKPOINT_PATH="$PWD/checkpoints/sam3/sam3.pt"

未设置该变量或 ``--sam3-endpoint`` 时，分割功能不可用；仅安装组件不会下载权重。VLA checkpoint 配置见 :ref:`dual-franka-vla`。

安全要求
--------

.. warning::

   标定（需人工扳动右臂）、手动技能测试、独立 VLA 诊断和任务运行全程，操作员必须值守在硬件急停（E-stop）旁。``Ctrl+C`` 或创建 ``STOP`` 文件仅为软件停止，正在执行的 RPC 仍可能继续完成，**不能替代硬件急停**。移动机械臂或开启运动前，先确认双臂工作空间与回位路径净空，并用小幅位移验证。触发急停或执行状态不确定后，先检查现场、复位控制器，再重启会话。

标定
----

``base_camera`` 和 ``d455_camera`` 都需要标定到 **右臂基座**。可使用内置的双臂 Franka 标定工具或 ROS `easy_handeye <https://github.com/IFL-CAMP/easy_handeye>`_，最终加载格式均为 YAML。腕部相机默认仅用于观测；若用腕部 RGBD 相机投影，需要配置手眼标定和投影视图。

采集器使用 RealSense RGB 图像，支持零畸变系数或非零的 ``distortion.brown_conrady`` 系数；其他非零畸变模型会拒绝采样。

**1. 准备环境**

在相机节点的 RPent 仓库根目录使用已安装的环境。若需独立安装标定依赖，可创建单独环境：

.. code-block:: bash

   uv venv .venv-calibration
   source .venv-calibration/bin/activate
   uv pip install -r robots/dual_franka/calibration/requirements.txt pyrealsense2

在右臂控制节点，先按 `libfranka 官方安装指南 <https://frankarobotics.github.io/docs/doc/libfranka/README.html#quick-install>`_ 安装与机器人固件兼容的开发库（含头文件和 CMake 配置），再编译状态读取程序：

.. code-block:: bash

   cmake -S robots/dual_franka/calibration -B robots/dual_franka/calibration/build \
     -DCMAKE_PREFIX_PATH=/absolute/path/to/libfranka/install
   cmake --build robots/dual_franka/calibration/build --parallel

编译后生成 ``robots/dual_franka/calibration/build/read_franka_state`` 可执行文件。标定时用它读取机械臂状态，不会移动机械臂。

* 本机读取：读取程序与采集器在同一节点，不传 ``--ssh-host``。
* 远程读取：用 ``--ssh-host`` 指定读取程序所在节点，并提前配置 SSH 免密登录。

下文命令中的相机序列号、机器人 IP 和程序路径均需替换为实际值。

**2. 启动相机并采集**

退出占用设备的程序，启动相机服务：

.. code-block:: bash

   python robots/dual_franka/calibration/raw_camera_service.py \
     --base-serial BASE_SERIAL --d455-serial D455_SERIAL

将 ChArUco 板固定在右臂末端，相机保持不动。默认板为 6×8 格、格边长 25 mm、
标记边长 18 mm、DICT_4X4_100、非 legacy 布局。其他板可通过
``--squares-x``、``--squares-y``、``--square-m``、``--marker-m`` 和
``--dictionary`` 配置，长度单位为米。
请实测打印后的格边长，确保与配置一致。

在同一相机节点另开终端，激活上一步选用的环境后运行：

.. code-block:: bash

   python robots/dual_franka/calibration/base_handeye_collect.py \
     --arm right --camera-serial BASE_SERIAL \
     --camera-url http://127.0.0.1:8765/raw/base \
     --ssh-host robot-right \
     --reader /absolute/path/to/read_franka_state --robot-ip ROBOT_IP \
     --output robots/dual_franka/calibration/sessions/base-to-right

打开 ``http://127.0.0.1:8767``，按以下步骤采样：

1. 确认机械臂处于 Idle 且无报错。人工调整右臂后，释放引导按钮，停稳后点击 ``Capture pose``。
2. 采集 20–30 个不同位置和角度，覆盖多个旋转轴；求解至少需要 10 组。
3. 用 ``Preview`` 查看样本，``Exclude`` 排除不合适的样本。样本调整后需重新求解。
4. 采完按 ``Ctrl+C`` 停止采集器。重新采集时，为 ``--output`` 指定新目录。

若从自己的电脑访问网页，先转发端口，再打开上面的地址：

.. code-block:: bash

   ssh -L 8767:127.0.0.1:8767 CAMERA_HOST

标定 D455 时复用采集命令，将序列号改为 ``D455_SERIAL``、URL 改为 ``http://127.0.0.1:8765/raw/d455``，并将 ``--output`` 设为 ``robots/dual_franka/calibration/sessions/d455-to-right``。

**3. 求解并导出**

.. code-block:: bash

   python robots/dual_franka/calibration/solve_base_handeye.py \
     robots/dual_franka/calibration/sessions/base-to-right --arm right
   python robots/dual_franka/calibration/export_dual_franka.py \
     robots/dual_franka/calibration/sessions/base-to-right/base_camera_extrinsic_candidate.json \
     --output robots/dual_franka/calibration/exports/base_to_right.yaml

D455 使用同样步骤，将会话目录和输出文件改为 ``d455-to-right`` 和
``d455_to_right.yaml``。检查会话中的 ``quality_report.json``，并通过独立实物
测量验证候选外参；求解成功或导出 YAML 不代表精度已验证。导出不会覆盖已有文件。
重新求解后，导出时使用新文件名，例如 ``robots/dual_franka/calibration/exports/base_to_right_v2.yaml``。
验证新结果后，再更新 ``perception.calibration`` 中的文件路径。

**4. 配置 RPent**

在自己的 robot config 中填写经过验证的 YAML 路径：

.. code-block:: yaml

   perception:
     calibration:
       base_camera: /absolute/path/to/base_to_right.yaml
       d455_camera: /absolute/path/to/d455_to_right.yaml

通过下文的 ``--robot-config`` 加载配置。
保留并核对 ``perception.base_frames`` 和定位边界；本工具不会自动标定左右基座关系。

腕部投影为可选功能。在示例配置中取消 ``perception.calibration`` 和
``perception.projection_views`` 下腕部条目的注释，并配置具有对齐深度和 RGB
内参的 RGBD 相机。每份腕部标定 YAML 顶层需包含 ``arm: left`` 或 ``arm: right``，
设置 ``parameters.eye_on_hand: true``，并将
``parameters.robot_effector_frame`` 设置为 ``left_ee_O_T_EE`` 或
``right_ee_O_T_EE``。``transformation`` 将相机坐标转换到对应末端坐标系。
RPent 将其与所选快照中的末端位姿组合；若位姿使用 ``left_base``，还会应用
配置的基座变换，最终输出 ``right_base`` 坐标。快照 TCP 位姿必须对应 O_T_EE，
并声明基座坐标系。默认的 Lumos 观测相机不会自动启用 RGBD 投影；选择腕部锚点前
必须完成这些配置。

标定结束后，停止本次标定启动的全部相机服务、采集器和机器人状态读取程序，再启动 RPent。

机器人配置
----------

若标定使用了独立 Python 环境，执行后续命令前请重新激活 RPent 的 ``.venv-dual-franka-real``。

启用机械臂运动前，请检查并修改仓库中的开发默认值：

* ``robots/dual_franka/config/example.yaml`` 包含机器人身份（两台机器人 IP、相机序列号/类型、夹爪连接）、工作空间几何（目标位姿、安全边界）、easy_handeye YAML 映射（见上方标定说明）和感知定位边界 + base-frame 变换。示例设置 ``realtime_config: ignore``；在 PREEMPT_RT 内核上可改为 ``enforce``。

RPent 会将该机器人配置转换成内部双节点 RLinf cluster 和环境对象。如需使用其他文件，请传入 ``--robot-config /path/to/robot_config.yaml``。

示例配置中，各相机的用途如下：

* ``base``、``left_wrist``、``right_wrist``：提供 RGB 图像，用于观察场景。
* ``d455``：提供 RGB 和对齐深度图像，可将图像中的选点转换为三维坐标。反投影需要该相机的有效标定。

``perception.projection_views`` 用于选择反投影视角，不控制相机是否采集深度；示例配置中应使用 ``d455``。

``rotate_delta`` 调整末端朝向，并尽量保持旋转开始时的位置。``rotation_hold.max_drift_m`` 设置旋转时允许的位置偏移上限，默认 ``0.10`` m（10 cm）；超出上限时中止本次调用并报错。

任务选择
--------

主要示例使用任务 ``2``。首次连接时，可先运行任务 ``0``，让规划器检查小幅平移、旋转和夹爪动作。直接用 ``--task-id 0`` 启动且未指定 ``--am-endpoint`` 时，RPent 不会启动 VLA，无需配置 VLA checkpoint，也不用加 ``--no-am``。

.. list-table::
   :header-rows: 1

   * - ID
     - 内容
     - VLA 使用要求
   * - 0
     - 规划器驱动的单技能检查
     - 禁止使用
   * - 1
     - 碗盘脏污分类，包含杯子和筷勺
     - 必须使用
   * - 2
     - 碗盘及两个杯子脏污分类，无筷勺
     - 可选
   * - 528
     - 将魔方的指定层转动 90°
     - 不使用

.. note::

   任务编号用于启动命令，分类任务使用任务名称生成 recipe 和记忆标识。修改任务时，请保持编号、名称与任务内容的对应关系，不要随意重排编号或将已有名称用于不同任务。

任务 ``1`` 中，碗盘内的蛋挞或蛋挞锡盘标记脏污：脏碗盘放入金属筐，干净碗盘和杯子放入纸盒；筷勺插入杯中。

任务 ``2`` 中，碗内的鸡块、盘子或杯子内的蛋挞锡盘标记脏污：脏物放入金属筐，干净物放入纸盒，不含筷勺。

运行任务 ``1`` 或 ``2`` 时，RPent 默认在本地启动 VLA 服务。指定 ``--am-endpoint`` 可连接已有服务。启用 VLA 后，两个分类任务都可使用 ``vla_right_grasp``、``vla_handoff`` 和 ``vla_left_place``。任务 ``2`` 也支持直接控制。

规划魔方单层转动
~~~~~~~~~~~~~~~~

任务 ``528`` 默认离线规划，每次只转一层。用以下命令生成 JSON 格式的模拟轨迹，无需配置规划器、提供 API 密钥或连接机械臂。

.. code-block:: bash

   python -m robots.dual_franka.cube --move U

如需用规划器离线演练，按\ :doc:`规划器配置指南 <../guides/configure_planner>`\ 在 ``rpent --robot dual_franka --task-id 528 --cube-mode offline --cube-move U`` 后加上规划器和模型参数。

独立命令用 ``--move`` 选择动作，``rpent`` 用 ``--cube-move``\ 。正对目标面看，``U`` 表示顺时针转动顶层（+Z），``R`` 表示顺时针转动右层（−Y）。逆时针转动用 ``"U'"`` 或 ``"R'"``\ 。默认边长为 0.055 米。

真机预览（\ ``--cube-mode preview``\ ）和执行（\ ``--cube-mode execute``\ ）都需要已运行的双臂 FR3 服务。服务须支持 ``native-pose-v2`` 协议并返回 Robotiq 2F-85 夹爪反馈。用 ``--env-endpoint`` 指定本机 HTTP 服务地址（127.0.0.1 或 localhost），``--robot-config`` 指定现场配置文件。

用 ``--cube-edge-m`` 指定实测边长，单位为米。魔方正面朝向 −X。左夹爪从 +Y 侧沿 X 轴闭合，夹住魔方左下部。执行时左臂控制器主动保持该位姿。

省略 ``--cube-center-m`` 后，任务从主相机和双腕相机读取 RGB-D 图像。现场配置须包含相机序列号、内参和手眼标定，深度图以米为单位并与彩色图对齐。任务根据左夹爪位置缩小搜索范围，分割彩色方块，再从每个可用视角估计魔方位姿。白色面和遮挡会影响分割。

``rpent`` 默认用 ``--cube-vision rgbd`` 根据深度和轮廓拟合立方体。要用 ``--cube-vision foundationpose``，请安装 `FoundationPose <https://github.com/NVlabs/FoundationPose>`_ 并下载\ `预训练权重 <https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i>`_，将 ``FOUNDATIONPOSE_DIR`` 指向源码目录。如果单独安装了 CUDA 环境，将 ``FOUNDATIONPOSE_PYTHON`` 指向该环境的 Python 解释器。

工作站启动脚本在相机模式下默认用 FoundationPose。用 ``CUBE_RIG`` 指定现场标定配置文件，用 ``CUBE_ENDPOINT`` 指定本机服务地址。脚本使用 ``.venv-franka`` 环境，默认魔方边长为 55 mm，可用 ``CUBE_EDGE_M`` 设置实测值。以下两条命令只读，无需配置规划器密钥。

.. code-block:: bash

   bash run_cube.sh locate
   bash run_cube.sh preview U

如果左臂握住魔方时的姿态与复位姿态不同，请在现场配置文件的 ``cube.left_hold_q_rad`` 中按 J1 到 J7 的顺序填入此时实测的关节角（弧度）。用 ``cube.max_hold_drift_rad`` 设置当前关节角向量与参考向量之间的欧氏距离上限（弧度）。复位目标 ``workspace.joint_reset_qpos`` 保持不变。

任务 528 在每个阶段开始前和每步运动后检查左臂姿态偏差。``locate`` 的输出中，``left_hold`` 显示检查结果，``joint_health`` 保留 RPC 原始报告。

FoundationPose 首次定位时配准魔方，之后把上次通过检查的位姿变换到各相机当前的坐标系中跟踪。渲染深度与实测深度之差的绝对值中位数超过 4 mm 时，系统会重新配准。掩码不足 180 个像素或深度误差达到 18 mm 的视角不参与融合。系统根据相机距离、深度误差和掩码面积分配权重，剔除魔方中心与最高权重视角的估计相距 35 mm 及以上的视角。Franka 还会核对深度表面和轮廓的拟合误差。

请查看 ``locate`` 输出的各路估计值、被排除的视角和阻止执行的原因。视觉规划至少需要两个有效视角。考虑魔方旋转对称性后，任意两路之间的朝向差不得超过 5°。使用 FoundationPose 时，各路朝向与实测左爪持方朝向的偏差也不得超过 5°。规划器根据融合位姿和每个有效视角的位姿分别检查双爪夹持位置和整段拧转轨迹。右爪指垫中点与各路估计转轴的距离都不得超过 8 mm。相机估计的中心间距仅供诊断。

用 ``CUBE_VISION=rgbd bash run_cube.sh locate`` 可在 CPU 上拟合。该模式要求各路中心间距不超过 4 mm，朝向与基座坐标轴的偏差不超过 5°。各有效视角的标定文件通过 ``calibration_status`` 报告状态，仅作诊断，不阻止执行。

规划器在实测的魔方坐标系中检查双臂夹持位置和方向。``locate`` 输出的 ``left_pad_offset_cube_m`` 是左夹爪两指垫中点相对魔方中心的偏移量，沿魔方的三个轴表示。右臂接近和拧转时，规划器根据魔方朝向修正姿态，补偿总角度最多为 2°。计划中的 ``cube_rotation_xyzw`` 和 ``compensated_rotation_xyzw`` 分别记录实测朝向和补偿后的朝向。``turn_axis_right_base`` 是右臂基座坐标系下的目标面外法线，对应补偿后的魔方局部 +Z 轴（U）或 −Y 轴（R）。

脚本启用 ``--cube-auto-grasp``，要求右夹爪完全张开并远离魔方。预览会检查双臂状态，规划接近、夹持和拧转过程，不发送运动指令。

``bash run_cube.sh execute U`` 使用已配置的 Claude 规划器，接近、闭合、拧转前分别要求现场确认。每次确认后，任务会重新定位，将未经限幅的位姿分别与首次和上次测量值比较。位置变化超过 2 mm 或朝向变化超过 0.025 弧度就会停止。闭合前，任务会复核接近终点。拧转前，任务根据最新定位和实测夹持状态规划全部 18 步，随后逐步检查双臂和夹爪反馈，拧转途中保持转轴不变。任一检查失败后，任务会停止，不会自动松爪或复位。请检查真实拧转结果后再报告成功。

若右夹爪已从 +Z 方向夹住顶层（\ ``U``\ ）或从 −Y 方向夹住右层（\ ``R``\ ），可在 ``rpent`` 命令中省略 ``--cube-auto-grasp``。此时也可直接用 ``--cube-center-m X Y Z`` 传入在右臂基座坐标系 ``right_base`` 下实测的魔方中心坐标，单位为米。手动传入中心坐标时，规划器假定魔方与基座坐标轴对齐，不使用视觉姿态补偿。

.. warning::

   运动前核对标定、限位和急停功能，检查整条路径的间隙。任务不检测整臂碰撞，也不会自动还原魔方。保持工作区无人并在现场监督各阶段。

.. _vla-grasp-demo:
.. _dual-franka-vla:

VLA 配置
--------

``PI05_CHECKPOINT_PATH`` 指向训练好的 Pi0.5 checkpoint，``DUAL_FRANKA_REPO_ID`` 是用于查找对应归一化统计的数据集 ID。

上述环境变量对应 ``--am-checkpoint`` 和 ``--pi05-repo-id``。repo ID 是 checkpoint 内对应归一化统计的相对目录，不是模型下载仓库名。checkpoint 必须包含：

.. code-block:: text

   actor/model_state_dict/full_weights.pt
   <DUAL_FRANKA_REPO_ID>/norm_stats.json

**预训练 checkpoint**

从 Hugging Face 下载 `双臂 Franka clean-desk checkpoint <https://huggingface.co/RLinf/RLinf-Pi05-RealWorld-DualFranka-Clean_Desk>`_。它用于执行 VLA 技能，物体的脏污分类由 RPent 规划器判断。

.. code-block:: bash

   uv pip install huggingface_hub
   hf download RLinf/RLinf-Pi05-RealWorld-DualFranka-Clean_Desk \
     --revision 4f43adc723dfe98fae806a131ad61999e1f95e4f \
     --local-dir ./models/pi05-dualfranka-clean-desk

   export PI05_CHECKPOINT_PATH="$PWD/models/pi05-dualfranka-clean-desk"
   export DUAL_FRANKA_REPO_ID=id_0

该 checkpoint 已包含 ``id_0/norm_stats.json``，请与权重一起保留，并按上例将 repo ID 设置为 ``id_0``。

.. warning::

	该 checkpoint 仅在我们的内部测试环境（机器人位姿、相机、工作空间布局和物体）上训练，切换到不同的环境时预计表现会较差。若要部署到你自己的机器上，请使用 RLinf 采集示教数据并微调你自己的 checkpoint，参见 `RLinf 双臂 Franka 指南 <https://rlinf.readthedocs.io/zh-cn/latest/rst_source/examples/embodied/dual_franka.html>`_ （采集 GELLO 示教数据、转换为 tcp_rot6d、运行 SFT，然后部署）。

.. _dual-franka-codex-isolation:

Codex 配置
----------------

使用 Codex 时，先按\ :ref:`planner-codex-isolation`\ 配置独立的运行目录并登录。

启动双节点 Ray 集群
--------------------

启动 Ray 前，在两个节点分别激活安装好的 ``.venv-dual-franka-real``。默认双节点部署为：

* 节点 ``0`` 是 Ray head：运行 RPent、环境 worker、左臂及夹爪控制器、base 相机和左腕相机。额外的 D455 由 RPent 在此本地打开；按需启动的本地 VLA、SAM3 服务也运行在这里。
* 节点 ``1`` 是 Ray worker：运行右臂及夹爪控制器和右腕相机，需要安装环境并启动 Ray，但不需要另起 RPent runner。

RLinf 按配置的节点创建相机句柄，不会跨节点搜索被移动的 USB 相机。腕部相机应接在对应机械臂的控制节点，并按实际设备填写型号和序列号。

.. warning::

   每个控制节点都必须在启动 Ray 前设置 ``RLINF_NODE_RANK``。

节点 ``0``：

.. code-block:: bash

   export RLINF_NODE_RANK=0
   ray stop --force
   ray start --head --port=6379 --node-ip-address=HEAD_IP

节点 ``1``：

.. code-block:: bash

   export RLINF_NODE_RANK=1
   ray stop --force
   ray start --address=HEAD_IP:6379 --node-ip-address=WORKER_IP

手动技能测试
------------

可先列出可调用的技能，再查看某个技能接受的参数及其类型。在仓库根目录运行：

.. code-block:: bash

   python robots/dual_franka/dual_franka_manual_call.py --list-primitives
   python robots/dual_franka/dual_franka_manual_call.py --schema vla_right_grasp

未指定服务地址时，脚本自动启动并连接所需服务，无需手动填写端口；退出时只关闭本次启动的服务。传入 ``--env-endpoint``、``--am-endpoint`` 或 ``--sam3-endpoint`` 可复用已有服务。连接已有 Env 不会复位。若新启动 Env，手动动作前先请求场景确认并执行一次复位；显式调用手动 ``reset`` 也会等待确认。列出技能和查看参数不启动服务。

例如，先看 schema，再执行左臂小幅平移：

.. code-block:: bash

   python robots/dual_franka/dual_franka_manual_call.py --schema move_delta
   python robots/dual_franka/dual_franka_manual_call.py \
     --primitive move_delta --params '{"arm":"left","delta_xyz":[0.01,0,0]}' \
     --robot-config robots/dual_franka/config/example.yaml

通过 ``--primitive NAME --params JSON`` 调用工具，不选择任务编号。示例配置的 ``vla.instruction`` 已填写 clean-desk 策略指令；更换 checkpoint 时可修改该值，或用 ``--instruction`` 覆盖。该配置只用于手动调用，任务 runner 仍使用已注册任务的指令。``--params`` 中的 ``prompt`` 记录技能意图，不替代策略指令。

设置好上文的 VLA checkpoint 和归一化统计变量后，可以执行一次抓取技能：

.. code-block:: bash

   python robots/dual_franka/dual_franka_manual_call.py \
     --primitive vla_right_grasp \
     --params '{"prompt":"grasp the bowl","max_chunks":1}' \
     --robot-config robots/dual_franka/config/example.yaml

独立 VLA 诊断控制台
~~~~~~~~~~~~~~~~~~~

该控制台独立运行 VLA，不经过智能体或注册任务。策略指令来自机器人配置中的 ``vla.instruction``，可用 ``--instruction`` 覆盖。请在源码仓库中运行；控制台按需启动环境和 VLA 服务，不启动 SAM3。

.. code-block:: bash

   python -m tests.e2e_tests.dual_franka.dual_franka_vla \
     --robot-config robots/dual_franka/config/example.yaml

启动后，在控制台输入：

* ``run N``：预测并执行 N 个动作块（每块是模型一次输出的一段连续动作）；不带 N 时持续运行，不在技能边界处停止。
* ``reset``：等待操作员回复 ``done`` 后，在同一环境中复位双臂；回复 ``abort`` 则不执行复位。
* ``quit``：退出控制台。

启动时不会自动回位。运行中按 ``Ctrl+C`` 或创建日志目录下的 ``STOP`` 文件可停止；正在执行的 RPC 仍可能完成，这不是硬件急停。
输入和预测保存为 JSON/NPZ。如果提示执行状态不确定，请检查现场后重启会话。

每块动作步数自动从 VLA 服务读取，也可用 ``--expected-action-steps`` 显式指定。

运行一个任务
------------

完成相机标定、机器人配置和 Ray 集群启动，并按 :doc:`../guides/configure_planner` 配置规划器。使用 Codex 前，先完成 :ref:`planner-codex-isolation`。

以下示例使用本地 VLA 服务运行任务 ``2``。先按上文设置 checkpoint 和归一化统计的环境变量，RPent 会自动启动环境和 VLA 服务。可用 ``--task-id`` 切换任务。

.. code-block:: bash

   rpent --robot dual_franka --task-id 2 \
     --planner codex --model gpt-6-astra --reasoning-effort xhigh \
     --robot-config robots/dual_franka/config/example.yaml \
     --memory-profile local --memory-dir ./memory/dual_franka

若要在任务 ``2`` 中直接控制双臂且不加载动作模型，请将示例末行的记忆参数替换为 ``--policy-mode code --no-am``。详见 :ref:`code-as-policy-no-am`\ 。

连接环境会初始化控制器和夹爪，但不复位机器人姿态。智能体先调用 ``request_scene_reset``：处理夹持物、恢复桌面并确认双臂回位路径安全后回复 ``done``，工具才执行复位并采集新观测。未确认或复位失败时禁止运动，每次新运行或会话都需要重新确认。

评测模式下，智能体调用 ``request_operator_verdict`` 请求判定。回复 ``success`` 或 ``failure`` 后，智能体才能结束任务。回复 ``continue`` 会清除先前的判定，智能体继续本次尝试，结束前须再次请求判定。

示例使用 Codex、``gpt-6-astra`` 和 ``xhigh`` 推理强度。也可将规划器和模型参数换为 ``--planner claude_code --model claude-opus-4-8``。模型与推理强度的配置见 :doc:`../guides/configure_planner`。

在同一条命令中按需追加参数：

* ``--explore``：探索并积累任务记忆，见下文。
* ``--explore --tui``：探索时在终端输入反馈；普通任务不支持单独使用 ``--tui``。
* ``--dashboard``：通过网页输入框提交任务、消息和确认。若未指定 ``--task-id``，Dashboard 默认会在选择任务前启动或连接共享 VLA 服务。探索时同时加 ``--explore``。不能与 ``--tui`` 同用。界面操作见 :doc:`../guides/dashboard`。

查看结果
--------

每次运行使用新的 ``--output-dir``。重点查看：

* ``transcript_*.json``：规划器消息、工具调用与结束结果。
* ``run.log`` 及各组件 ``*_server.log``：运行或启动错误。
* ``states.json`` 及其引用的图像、深度和机器人状态文件：每步执行后的观测证据。
* ``operator_events.json``：复位确认与人工判定。

探索模式的逐会话状态和人工记录位于 ``sessions/session_<NNN>/``。真机任务成功以操作员判定为准，RPC 成功或规划器自己的 ``finish`` 文本不能替代该判定。通用目录说明见 :ref:`run-output-files`。

工具与状态产物
--------------

双臂 Franka 扩展提供 ``view_env_state``、``view_camera_meta``、``move_delta``、``rotate_delta``、``open_gripper``、``close_gripper`` 和 ``vla_right_grasp`` / ``vla_handoff`` / ``vla_left_place``。每次解析式运动只会作用于一条臂（``left`` 或 ``right``）。所有会改变环境状态的工具都会将每条臂的状态以及同步的 left-wrist、base 和 right-wrist 图像保存到 ``states.json`` 及每步的图像和深度文件中。

探索模式（人工复位与判定）
--------------------------

在任务运行命令后追加 ``--explore``，即可启用探索模式。``--explore-attempts-per-session`` 设置每个规划器会话的尝试次数，``--explore-sessions`` 设置会话数；终端交互再加 ``--tui``，网页交互改用 ``--dashboard``。

每个规划器会话先通过 ``request_scene_reset`` 请求场景确认。处理夹持物体、恢复场景后回复 ``done``；机器人复位成功并取得相机和状态观测后开始一次尝试，复位失败时不允许运动。``--explore-attempts-per-session`` 限制每个会话的尝试次数。普通任务和探索模式通过 ``--env-endpoint`` 接入的外部服务都必须声明 ``explicit_reset_only=True``。

``request_operator_verdict`` 请求 ``success``、``failure``、``continue`` 或 ``abort``，可附备注。其中 success/failure 答复判定当前尝试，``continue`` 继续尝试，``abort`` 停止探索。后续运动会清除先前判定；关闭终端输入也会停止探索。

使用 Codex/Claude 并加 ``--tui`` 时，确认回复使用显示的请求 ID，例如 ``/operator <request-id> done`` 或 ``/operator <request-id> success 物体已提起``；普通消息发送给智能体。不加 ``--tui`` 时直接按提示答复；使用 ``--dashboard`` 时在 Dashboard 消息输入框中输入下述命令。

日志与记忆
~~~~~~~~~~

``sessions/session_<NNN>/`` 保存相机和机器人状态，``exploration.json`` 记录尝试边界，``operator_events.json`` 记录人工反馈。失败尝试的记录会保留，工作笔记位于 ``<memory-dir>/_internal/inbox/<recipe_tag>/wip/``。

默认启用 memory 合并。正常结束后合并合法的 ``global`` / ``task-family`` 草稿，包括失败尝试的经验；成功时还将完整的 audit/recipe 文件对保存到 ``task-specific``。使用 ``--no-auto-merge-memory`` 可保留记录而不合并。运行错误、中止、切换任务或关闭 Dashboard 会话时不合并。记忆目录说明见 :doc:`../guides/memory`。

探索命令
~~~~~~~~

在 Codex/Claude 终端交互（``--explore --tui``）或 Dashboard 探索中，可使用：

* ``/success`` 或 ``/failure``：结束整个任务，而不只是判定当前尝试。成功要求场景已确认且复位成功；终端中可在首次复位前用 ``/failure`` 结束任务，Dashboard 中则需先用 ``/done`` 或 ``/abort`` 回答待处理的复位请求。
* ``/done``：确认待处理的场景复位请求。
* ``/continue``：回答待处理的判定请求并继续尝试。
* ``/abort``：停止任务，相机不可用时也可使用。

每条命令单独输入。不带斜杠的 ``success``、``failure`` 等词语是发给智能体的普通消息。已发送的机器人动作或 RPC 可能需返回后才能结束任务；这些命令不是急停。

Flash 回放
----------

双臂使用共享的 :ref:`Franka Flash 流程 <franka-flash>`。以下以任务 ``0`` 为例；其他任务应同时替换生成和回放参数中的任务编号。生成任务卡时使用
``--robot dual_franka --task dual_franka_t0``，回放时使用
``--robot dual_franka --planner flash --task-id 0``，并提供双臂任务卡及配置。
平移标注使用具有深度和有效标定的 ``base``、``d455``、``left_wrist`` 或
``right_wrist`` 相机。移动原语通过 ``arm: left`` 或 ``arm: right`` 指定机械臂；
左臂工作空间检查会把共享的右基座目标坐标转换到左基座坐标系。

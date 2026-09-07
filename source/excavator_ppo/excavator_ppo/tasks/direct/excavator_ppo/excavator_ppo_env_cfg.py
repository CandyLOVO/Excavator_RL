from excavator_ppo.robots.excavator import EXCAVATOR_CFG  # 挖掘机机器人配置
# from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG

from isaaclab.assets import ArticulationCfg, RigidObjectCfg #机器人配置、刚体物体配置
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg #交互场景配置，环境数量、环境间距、物理复制
from isaaclab.sim import SimulationCfg, PhysxCfg  #模拟配置，时间步长、渲染间隔、物理引擎配置
from isaaclab.utils import configclass
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.sensors import RayCasterCfg, ContactSensorCfg, patterns
import isaaclab.terrains as terrain_gen
from isaaclab.terrains.terrain_generator import TerrainGenerator
import isaaclab.sim as sim_utils
import math
import numpy as np


class ColoredTrackTerrainGenerator(TerrainGenerator):
    """Apply natural colors to the six generated terrain sections."""

    SECTION_COLORS = np.asarray(
        [
            (55, 38, 24, 255),                # very dark compacted earth
            (45, 27, 18, 255),                # very dark rough brown soil
            (48, 45, 40, 255),                # dark rocky stepped ground
            (65, 35, 18, 255),                # dark earth mounds
            (38, 34, 28, 255),                # very dark gravel / obstacles
            (52, 39, 24, 255),                # dark compacted dirt finish
        ],
        dtype=np.uint8,
    )

    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        vertices = self.terrain_mesh.vertices
        y_min = float(np.min(vertices[:, 1]))
        section_length = float(cfg.size[1])
        columns = np.floor((vertices[:, 1] - y_min) / section_length).astype(np.int64)
        columns = np.clip(columns, 0, len(self.SECTION_COLORS) - 1)
        self.terrain_mesh.visual.vertex_colors = self.SECTION_COLORS[columns]

@configclass
class ExcavatorPpoEnvCfg(DirectRLEnvCfg):
    # env
    decimation = 2 #2个模拟时间步更新一次动作
    episode_length_s = 130.0  # 更长episode给挖掘机更多时间完成复杂地形

    # - spaces definition
    action_space = 6
    observation_space = 261  # 253 + 8 (机械臂力矩3 + 铲斗接触力1 + 速度缺额1 + 铲斗相对坐标3)
    state_space = 0

    # Paper ablation settings. All variants inherit every physical, terrain,
    # observation and training setting from this common configuration.
    method = "sage"
    policy_action_dim = 6
    control_upper = True
    reward_gate_mode = "struggling"

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=decimation,
        physx=PhysxCfg(
            gpu_collision_stack_size=2**27,  # 128MB，修复 collisionStackSize overflow（默认2^26不够）
        ),
    )

    # robot(s)
    robot_cfg: ArticulationCfg = EXCAVATOR_CFG.replace(prim_path="/World/envs/env_.*/Robot") #替换所有副本路径

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=1024,  # RTX 4080 Laptop 12GB: 1024 环境平衡显存与吞吐
        env_spacing=10.0, 
        replicate_physics=True, 
    )

    # 高度扫描传感器（RayCaster）
    height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(1.0, 0.0, 20.0)),  # 向前偏移 1m，高度 20m
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.5, size=[8.0, 6.0]), #分辨率0.5m，范围8m×6m，17*13个采样点
        debug_vis=True,
        mesh_prim_paths=["/World/ground"],
    )

    # 铲斗接触传感器（检测 bucket 与地面的接触力，为机械臂支撑行为提供反馈）
    bucket_contact_sensor = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/bucket_pitch_link",
        update_period=0.0,    # 每步更新
        history_length=1,
        debug_vis=False,
        filter_prim_paths_expr=["/World/ground"],  # 仅检测与地面的接触
    )

    # command配置（4 维: lin_vel_x, lin_vel_y, ang_vel_yaw, heading）
    num_commands = 4
    heading_command = True      # heading 模式：从 heading 误差重新计算 ang_vel_yaw
    command_resampling_time = 10.0  # 命令重采样间隔 (s)
    lin_vel_x_range = [0.5, 2.0]    # 前进速度 (m/s)，与轮子最大线速~2.0m/s匹配
    lin_vel_y_range = [0.0, 0.0]    # 侧向速度（m/s)
    ang_vel_yaw_range = [0.0, 0.0]  # 偏航角速度范围（heading 模式下由误差重算）
    heading_range = [math.pi / 2, math.pi / 2]  # 目标航向 +y（π/2 rad）    
    heading_kp = 2.8            # 期望角速度的比例增益
    max_ang_vel = 2.5           # 期望角速度截断上限(rad/s)，会受物理限制约束

    # 地形配置
    track_num_stages = 6          # 地形阶段数
    track_width = 50.0            # 赛道宽度 (m)
    track_section_length = 20.0   # 每段地形沿 y 方向长度 (m)
    track_difficulty = 0.5        # 地形难度（0.0~1.0），控制随机粗糙度、障碍密度/高度、波浪振幅、台阶高度等参数
    _border_width = 0.0           # 地形边界平坦区 (m)
    random_start_col_min = 0      # 初始列随机下界（包含）
    random_start_col_max = 4      # 初始列随机上界（包含），保留 col 5 作为终点区

    TRACK_TERRAINS_CFG = TerrainGeneratorCfg(
        class_type=ColoredTrackTerrainGenerator,
        size=(track_width, track_section_length),  # 每段地形尺寸
        border_width=_border_width,
        num_rows=1,                    # 赛道数量
        num_cols=track_num_stages,     # 地形段数
        horizontal_scale=0.1,
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False, #关闭地形缓存，每次训练都生成新地形
        curriculum=True, #启用课程学习，随着训练进展逐渐增加地形难度
        difficulty_range=(track_difficulty, track_difficulty),
        sub_terrains={
            # 字典顺序决定列映射，勿调换 !!
            "flat_start": terrain_gen.MeshPlaneTerrainCfg(
                proportion=1.0 / 6,          # col 0 — 起点平地
            ),
            "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                proportion=1.0 / 6,          # col 1 — 随机粗糙地形
                noise_range=(0.01, 0.10),  
                noise_step=0.02,
                border_width=0.25, 
            ),
            "pyramid_stairs": terrain_gen.HfPyramidStairsTerrainCfg(
                proportion=1.0 / 6,          # col 2 — 金字塔台阶（模拟采矿阶梯/土方边坡）
                step_height_range=(0.2, 0.4),
                step_width=4.0,               # 台阶宽度
                platform_width=4.0,           # 顶部平台
                border_width=0.25,
            ),
            "wave": terrain_gen.HfWaveTerrainCfg(
                proportion=1.0 / 6,          # col 3 — 波浪起伏（模拟工地土堆/缓坡山丘）
                amplitude_range=(0.10, 0.8), # 振幅
                num_waves=2,                  # 波周期
                border_width=0.25,
            ),
            "discrete_obstacles": terrain_gen.HfDiscreteObstaclesTerrainCfg(
                proportion=1.0 / 6,          # col 4 — 离散障碍物（纯凸起，需配合机械臂翻越）
                obstacle_height_mode="fixed", # 只生成凸起障碍物，无凹坑
                obstacle_height_range=(0.15, 0.45), # 障碍高度
                obstacle_width_range=(4.0, 6.0),     # 障碍宽度
                num_obstacles=40, 
                platform_width=5.0,
                border_width=0.25,
            ),
            "flat_end": terrain_gen.MeshPlaneTerrainCfg(
                proportion=1.0 / 6,          # col 5 — 终点平地
            ),
        },
    )

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator", #使用地形生成器而非导入预制地形
        terrain_generator=TRACK_TERRAINS_CFG,
        visual_material=None,  # 使用生成器写入的自然地貌顶点颜色
        max_init_terrain_level=0,   # 不使用课程升降级
        collision_group=-1, 
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="max",
            restitution_combine_mode="min",
            static_friction=1.0,
            dynamic_friction=0.8,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    body_dof_name = ["body_yaw_joint", "boom_pitch_joint", "forearm_pitch_joint", "bucket_pitch_joint"] #无所谓顺序，只是提供查询字典
    wheel_dof_name = ["left_wheel_joint", "left_front_wheel_joint", "left_behind_wheel_joint", "right_wheel_joint", "right_front_wheel_joint", "right_behind_wheel_joint"]
    left_wheel_dof_name = ["left_wheel_joint", "left_front_wheel_joint", "left_behind_wheel_joint"] #1、2、3
    right_wheel_dof_name = ["right_wheel_joint", "right_front_wheel_joint", "right_behind_wheel_joint"] #4、5、6
    
    # 控制缩放
    action_scale = 8.2  # 履带速度控制缩放，v_max = ω_limit × r_wheel = 8.2 rad/s × 0.245 m ≈ 2.0 m/s
    position_action_scale = 2.5  # 机械臂位置控制缩放，每步最大位置增量 = 1.0 × dt（1/120*2） × 1.5 = 0.025 rad -> 1.5 rad/s
    body_yaw_scale = 2.5  # 车体偏航控制缩放，每步最大偏航增量 = 1.0 × dt × 1.5 = 0.025 rad -> 1.5 rad/s

    # 速度跟踪奖励参数
    tracking_lin_vel_sigma = 0.5      # exp(-error/sigma) 的衰减因子，越小奖励越集中于精确匹配
    tracking_ang_vel_sigma = 1.0  # 角速度跟踪奖励衰减因子
    heading_sigma_near = 0.15       # 朝向对齐奖励的衰减因子（近区，<45°精确对齐）
    heading_sigma_far = 1.0    # 朝向对齐奖励的衰减因子（远区，≥45°持续梯度）
    base_height_target = 0.5   # 期望底盘离地高度 (m)

    # 观测缩放因子 scale ≈ 1/典型最大值，让观测大致归一化到 [-1, 1] 范围
    lin_vel_scale = 0.5        # 线速度缩放：v_max ≈ 2.0 m/s -> 1.0
    ang_vel_scale = 0.38       # 角速度缩放
    dof_pos_scale = 1.0        # 关节位置缩放
    dof_vel_scale = 0.5        # 机械臂关节速度缩放：max ≈ 2.0 -> 1.0
    wheel_vel_scale = 0.122    # 轮子速度缩放：velocity_limit = 8.2 rad/s -> 1.0（≈1/8.2）
    height_scale = 1.0         # 高度测量缩放（数据已 clip 到 [-1, 1]）
    base_height_offset = 0.5   # excavator.py 中的 init_state pos z 定义
    arm_torque_scale = 0.00001 # 机械臂力矩缩放：typical stiffness ~500k → torque ~10k-50k → 归一化到 ~0.1-0.5
    contact_force_scale = 0.00002 # 铲斗接触力缩放
    bucket_rel_pos_scale = 0.2     # 铲斗末端相对底盘坐标缩放：典型 5m -> 1.0


@configclass
class ChassisOnlyEnvCfg(ExcavatorPpoEnvCfg):
    """Two-action chassis baseline with a six-dimensional action history."""

    method = "chassis_only"
    action_space = 2
    policy_action_dim = 2
    control_upper = False
    reward_gate_mode = "struggling"


@configclass
class UngatedJointEnvCfg(ExcavatorPpoEnvCfg):
    """Six-action joint policy whose reward gate is always open."""

    method = "ungated_joint"
    reward_gate_mode = "constant"


@configclass
class SageEnvCfg(ExcavatorPpoEnvCfg):
    """Six-action SAGE policy gated by the measured struggling intensity."""

    method = "sage"
    reward_gate_mode = "struggling"

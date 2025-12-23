import sys
import os
import torch
import numpy as np
import yaml

# =============================================================================
# 1. 路径与环境设置
# =============================================================================
current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)
RDT_ROOT = parent_directory 

if RDT_ROOT not in sys.path:
    sys.path.insert(0, RDT_ROOT)

try:
    from models.rdt_inferencer import RDTInferencer
except ImportError:
    # 备用路径（根据你的环境调整）
    sys.path.insert(0, "/home/jiangjiahao/research/human_pre/RoboTwin/policy/RDT2")
    from models.rdt_inferencer import RDTInferencer

# =============================================================================
# 2. 模型包装类
# =============================================================================
class RDTWrapper:
    def __init__(self, usr_args, ckpt_path):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 加载 YAML 配置
        config_path = usr_args.get('config_path')
        print(f"[RDT] Loading config from {config_path}")
        with open(config_path, "r") as f:
            self.model_config = yaml.safe_load(f)

        # 初始化核心推理器
        # 注意：这里会加载 VLM 和 Normalizer，请确保 deploy_policy.yml 里的路径正确
        self.inferencer = RDTInferencer(
            config=self.model_config,
            pretrained_path=ckpt_path,
            normalizer_path=usr_args['normalizer_path'],
            pretrained_vision_language_model_name_or_path=usr_args['vlm_path'],
            device=self.device,
            dtype=torch.bfloat16, 
        )
        
        self.current_instruction = ""
        self.current_obs = None 

    def reset(self):
        self.current_instruction = ""
        self.current_obs = None
        if hasattr(self.inferencer, 'reset'):
            self.inferencer.reset()

    def set_instruction(self, instruction):
        self.current_instruction = instruction

    def update_obs(self, obs_dict):
        self.current_obs = obs_dict

    def get_action(self):
        if self.current_obs is None:
            raise ValueError("Observation not set before get_action")

        # 调用 RDTInferencer 进行推理
        # 输出形状通常为 (T, D) 例如 (24, 14)
        action_chunk = self.inferencer.step(
            observations=self.current_obs,
            instruction=self.current_instruction
        )
        
        if isinstance(action_chunk, torch.Tensor):
            action_chunk = action_chunk.detach().cpu().numpy()
            
        return action_chunk

# =============================================================================
# 3. 核心功能函数
# =============================================================================

def get_model(usr_args):
    """ 初始化模型，逻辑兼容 eval.sh 的传参 """
    model_name_or_path = usr_args["ckpt_setting"]
    checkpoint_id = usr_args["checkpoint_id"]
    CKPT_BASE_DIR = "/home/jiangjiahao/data/ckpt/RDT2/rdt" 
    
    ckpt_path = None
    # 逻辑：优先尝试直接路径，否则拼接 checkpont-id
    if os.path.exists(model_name_or_path):
        ckpt_path = model_name_or_path
        if checkpoint_id and str(checkpoint_id).lower() != "null":
             possible = os.path.join(model_name_or_path, f"checkpoint-{checkpoint_id}")
             if os.path.exists(possible): ckpt_path = possible
    else:
        base = os.path.join(CKPT_BASE_DIR, model_name_or_path)
        if checkpoint_id and str(checkpoint_id).lower() != "null":
             ckpt_path = os.path.join(base, f"checkpoint-{checkpoint_id}")
        else:
             ckpt_path = base

    if not os.path.exists(ckpt_path):
        print(f"[RDT Error] Checkpoint path not found: {ckpt_path}")

    model = RDTWrapper(usr_args, ckpt_path)
    return model


def encode_obs(observation):
    """
    [关键修正]：完全对其参考代码的解析逻辑
    参考代码：observation["agent_pos"] = observation["joint_action"]["vector"]
    """
    # 1. 提取 State (Proprioception)
    # RobotWin 平台特性：状态信息存储在 'joint_action'['vector'] 中
    if "joint_action" in observation and "vector" in observation["joint_action"]:
        state = observation["joint_action"]["vector"]
    else:
        # Fallback，以防万一
        print("[Warning] 'joint_action' not found, looking for 'agent_pos' or 'qpos'")
        state = observation.get("agent_pos", observation.get("qpos", np.zeros(14)))

    # 2. 提取图像
    # 参考代码直接从 observation["observation"] 取 head/left/right_camera
    # RDTInferencer 期待的 key 是训练时的 key (cam_high, cam_left_wrist, cam_right_wrist)
    
    # 这里的 mapping 必须与你的 deploy_policy.yml 以及 RDT 训练配置一致
    mapping = {
        'head_camera': 'cam_high',
        'left_camera': 'cam_left_wrist',
        'right_camera': 'cam_right_wrist'
    }
    
    images = {}
    # 处理 observation 层级差异（有些环境直接在根目录，有些在 observation 键下）
    src_root = observation["observation"] if "observation" in observation else observation

    for src_key, target_key in mapping.items():
        if src_key in src_root:
            img_data = src_root[src_key]
            # 处理可能的 dict 包装 (如 {"rgb": array})
            if isinstance(img_data, dict) and "rgb" in img_data:
                images[target_key] = img_data["rgb"].astype(np.uint8)
            else:
                images[target_key] = img_data.astype(np.uint8)

    encoded_obs = {
        'images': images,
        'state': state.astype(np.float32)
    }
    return encoded_obs


def reset_model(model):
    model.reset()


def eval(TASK_ENV, model, observation):
    """
    核心评估循环：引入 Receding Horizon Control (RHC) 解决抖动
    """
    # 1. 初始编码
    obs = encode_obs(observation)
    model.update_obs(obs)
    
    # 2. 获取指令
    instruction = TASK_ENV.get_instruction()
    print(f"[RDT] Start Episode. Instruction: {instruction}")
    model.set_instruction(instruction)
    
    # =========================================================================
    # [关键防抖设置]
    # RDT一次预测 24-64 步 (rdt_step)，但我们只执行前 8 步。
    # 然后利用新观测重新推理。这能极大抑制累积误差导致的抖动。
    # 建议值：4 ~ 8。设为 1 最平滑但推理最慢。设为 24 (同step) 最快但最抖。
    # =========================================================================
    EXECUTION_HORIZON = 24
    
    # 循环直到本条指令完成或超时
    # 注意：TASK_ENV 外部可能还有一层循环，但这里我们需要控制执行节奏
    while not TASK_ENV.check_success() and TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
        
        # A. 推理 (Inference)
        # 获取未来的动作序列，例如 (24, 14)
        try:
            full_actions = model.get_action() 
        except Exception as e:
            print(f"[RDT Error] Inference failed: {e}")
            break

        # B. 截断执行 (Receding Horizon Execution)
        # 只取前 N 步执行
        actions_to_run = full_actions[:EXECUTION_HORIZON]

        for action in actions_to_run:
            # 1. 执行一步
            TASK_ENV.take_action(action)
            
            # 2. 检查环境状态
            if TASK_ENV.check_success() or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
                break
            
            # 3. [关键] 获取最新观测并更新模型输入
            # 虽然我们在这个小循环里不重新推理，但必须拿到最新观测
            # 以便跳出小循环后的下一次推理使用的是最新状态
            raw_obs = TASK_ENV.get_obs()
            obs = encode_obs(raw_obs)
            model.update_obs(obs)
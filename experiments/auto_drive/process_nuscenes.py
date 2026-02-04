import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import Box
import json, os, cv2
from pathlib import Path
from pyquaternion import Quaternion
from typing import Dict, List, Tuple
import pickle

class NuScenesProcessor:
    def __init__(self, dataroot: str, version: str = 'v1.0-mini'):
        self.nusc = NuScenes(version=version, dataroot=dataroot, verbose=True)
        self.dataroot = Path(dataroot)
        self.version = version
        
    def _get_ego_velocity(self, sample_token: str) -> np.ndarray:
        """计算自车速度（简化版：使用前后帧差分）"""
        sample = self.nusc.get('sample', sample_token)
        sd = self.nusc.get('sample_data', sample['data']['CAM_FRONT'])
        ego_pose = self.nusc.get('ego_pose', sd['ego_pose_token'])
        
        # 尝试获取下一帧
        if sd['next']:
            next_sd = self.nusc.get('sample_data', sd['next'])
            next_ego_pose = self.nusc.get('ego_pose', next_sd['ego_pose_token'])
            dt = (next_sd['timestamp'] - sd['timestamp']) / 1e6
            if dt > 0:
                vel = (np.array(next_ego_pose['translation']) - 
                       np.array(ego_pose['translation'])) / dt
                return vel
        return np.zeros(3)  # 默认为零
    
    def _get_control_signal(self, sample_token: str, next_sample_token: str) -> np.ndarray:
        """构建自动驾驶控制信号作为动作标签"""
        if not next_sample_token:
            return np.zeros(7)
        
        # 获取当前和下一帧的ego pose
        curr_sample = self.nusc.get('sample', sample_token)
        next_sample = self.nusc.get('sample', next_sample_token)
        
        curr_sd = self.nusc.get('sample_data', curr_sample['data']['CAM_FRONT'])
        next_sd = self.nusc.get('sample_data', next_sample['data']['CAM_FRONT'])
        
        curr_pose = self.nusc.get('ego_pose', curr_sd['ego_pose_token'])
        next_pose = self.nusc.get('ego_pose', next_sd['ego_pose_token'])
        
        # 计算相对运动
        dt = (next_sd['timestamp'] - curr_sd['timestamp']) / 1e6
        rel_translation = np.array(next_pose['translation']) - np.array(curr_pose['translation'])
        rel_velocity = rel_translation / dt if dt > 0 else np.zeros(3)
        
        # 计算相对旋转（偏航角变化）
        q1 = Quaternion(curr_pose['rotation'])
        q2 = Quaternion(next_pose['rotation'])
        rel_q = q2 * q1.inverse
        yaw_change = rel_q.yaw_pitch_roll[0]  # 偏航角
        
        # 构建7维控制信号: [steering, throttle, brake, gear, vel_x, vel_y, yaw_rate]
        # 注意：这是简化映射，真实情况需要从CAN总线数据获取
        action = np.zeros(7)
        action[0] = np.clip(yaw_change * 2.0, -1.0, 1.0)  # 转向角
        action[1] = max(0, rel_velocity[0] * 0.5)         # 油门
        action[2] = max(0, -rel_velocity[0] * 0.5)        # 刹车
        action[3] = 1 if rel_velocity[0] > 0.1 else 0     # 档位
        action[4:6] = rel_velocity[0:2]                   # x, y 速度
        action[6] = yaw_change / dt if dt > 0 else 0      # 偏航率
        
        return action
    
    def process_scene(self, scene_token: str) -> List[Dict]:
        """处理一个场景的所有样本"""
        scene = self.nusc.get('scene', scene_token)
        samples = []
        
        # 获取该场景所有样本
        sample_token = scene['first_sample_token']
        while sample_token:
            samples.append(self.nusc.get('sample', sample_token))
            sample_token = self.nusc.get('sample', sample_token)['next']
        
        processed_episodes = []
        for i in range(len(samples) - 1):  # 需要下一帧作为动作目标
            sample = samples[i]
            next_sample = samples[i + 1] if i + 1 < len(samples) else None
            
            # 收集多视角图像路径
            image_paths = {}
            for cam_channel in ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT']:
                cam_token = sample['data'][cam_channel]
                cam_data = self.nusc.get('sample_data', cam_token)
                image_paths[cam_channel] = str(self.dataroot / cam_data['filename'])
            
            # 生成语言指令（可根据场景描述或启发式生成）
            scene_desc = self.nusc.get('scene', sample['scene_token'])['description']
            instruction = self._generate_instruction(scene_desc, sample)
            
            # 获取动作标签
            action = self._get_control_signal(
                sample['token'], 
                next_sample['token'] if next_sample else None
            )
            
            episode = {
                'episode_id': f"{scene_token}_{i}",
                'scene_token': scene_token,
                'sample_token': sample['token'],
                'image_paths': image_paths,
                'instruction': instruction,
                'action': action.tolist(),
                'timestamp': sample['timestamp'],
                'next_sample_token': next_sample['token'] if next_sample else None
            }
            processed_episodes.append(episode)
        
        return processed_episodes
    
    def _generate_instruction(self, scene_desc: str, sample: Dict) -> str:
        """根据场景和样本生成语言指令"""
        # 基础指令
        base_instruction = "Drive safely on the road."
        
        # 检查是否有障碍物
        ann_tokens = sample['anns']
        if ann_tokens:
            categories = []
            for ann_token in ann_tokens[:3]:  # 只看前3个标注
                ann = self.nusc.get('sample_annotation', ann_token)
                categories.append(ann['category_name'].split('.')[0])
            if categories:
                unique_cats = list(set(categories))
                objects = ', '.join(unique_cats[:2])
                base_instruction = f"Drive safely, watching for {objects} ahead. {base_instruction}"
        
        return base_instruction
    
    def create_dataset(self, output_dir: str = './processed_nuscenes'):
        """创建完整的数据集"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        all_episodes = []
        action_stats = {'values': []}
        
        print(f"Processing {len(self.nusc.scene)} scenes...")
        for scene in self.nusc.scene:
            episodes = self.process_scene(scene['token'])
            all_episodes.extend(episodes)
            
            # 收集动作值用于统计
            for ep in episodes:
                action_stats['values'].append(ep['action'])
        
        # 计算动作统计量（用于归一化）
        actions_array = np.array(action_stats['values'])
        action_stats['mean'] = np.mean(actions_array, axis=0).tolist()
        action_stats['std'] = np.std(actions_array, axis=0).tolist()
        action_stats['q01'] = np.percentile(actions_array, 1, axis=0).tolist()
        action_stats['q99'] = np.percentile(actions_array, 99, axis=0).tolist()
        
        # 保存数据集
        dataset = {
            'episodes': all_episodes,
            'action_stats': action_stats,
            'metadata': {
                'version': self.version,
                'num_episodes': len(all_episodes),
                'num_scenes': len(self.nusc.scene)
            }
        }
        
        # 保存为多个文件（避免单个文件过大）
        chunk_size = 1000
        for i in range(0, len(all_episodes), chunk_size):
            chunk = all_episodes[i:i + chunk_size]
            chunk_file = output_dir / f'episodes_{i//chunk_size:03d}.json'
            with open(chunk_file, 'w') as f:
                json.dump(chunk, f, indent=2)
        
        # 保存统计信息
        stats_file = output_dir / 'action_stats.pkl'
        with open(stats_file, 'wb') as f:
            pickle.dump(action_stats, f)
        
        # 保存数据集清单
        manifest = {
            'chunk_files': [f'episodes_{i//chunk_size:03d}.json' 
                           for i in range(0, len(all_episodes), chunk_size)],
            'action_stats_file': 'action_stats.pkl',
            'total_episodes': len(all_episodes)
        }
        with open(output_dir / 'dataset_manifest.json', 'w') as f:
            json.dump(manifest, f, indent=2)
        
        print(f"Dataset created with {len(all_episodes)} episodes")
        print(f"Action stats - Mean: {action_stats['mean']}")
        print(f"Output directory: {output_dir}")
        
        return output_dir

if __name__ == "__main__":
    processor = NuScenesProcessor(
        dataroot='/home/lab406/VLA_baseline/nuscenes',  # 修改为你的路径
        version='v1.0-mini'
    )
    output_dir = processor.create_dataset('./data/processed_nuscenes_mini')
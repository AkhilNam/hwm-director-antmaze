"""Diagnose the original-D4RL install: import, env creation, dataset, one reset/step."""
import sys
import traceback

name = sys.argv[1] if len(sys.argv) > 1 else 'antmaze-medium-diverse-v2'
try:
    import d4rl.locomotion  # noqa: F401
    print('d4rl.locomotion import ok')
except Exception:
    traceback.print_exc()
import gym
import d4rl  # noqa: F401
print('antmaze ids:', sorted(k for k in gym.envs.registry.env_specs if 'antmaze' in k)[:12])
from hwm_unified.d4rl_support import D4RLMazeEnv, episodes_from_d4rl
eps = episodes_from_d4rl(name)
print('episodes', len(eps), 'transitions', sum(len(e['actions']) for e in eps), 'has goals', 'desired_goal' in eps[0])
env = D4RLMazeEnv(name)
o, _ = env.reset(seed=0)
print('reset', {k: v.shape for k, v in o.items()}, 'start', o['achieved_goal'], 'goal', o['desired_goal'],
      'max steps', env.spec.max_episode_steps, 'scaling', env.unwrapped.maze.maze_size_scaling)
o, r, term, trunc, info = env.step([0.0] * 8)
print('step ok', r, info.get('success'))

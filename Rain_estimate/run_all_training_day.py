#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动化训练脚本：按顺序对每个事件进行 Day irCNN Stage2 训练
当前数据有 5 个事件：1, 2, 3, 4, 6
分别以每个事件作为验证集，其余事件作为训练集
"""

import os
import sys
import subprocess
import datetime

def run_training(val_event_id):
	"""
	运行单次训练，以指定事件作为验证集
	
	Args:
		val_event_id: 验证集事件ID
	
	Returns:
		bool: 训练是否成功
	"""
	print(f"\n{'='*80}")
	print(f"开始训练: Val(Event {val_event_id})")
	print(f"时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
	print(f"{'='*80}\n")
	
	cmd = [
		sys.executable,
		'Rain_estimate/Day_irCNN_train_stage2.py',
		'--val-event-id', str(val_event_id)
	]
	
	# 获取项目根目录（run_all_training.py 的父目录）
	script_dir = os.path.dirname(os.path.abspath(__file__))
	project_root = os.path.dirname(script_dir)
	
	try:
		result = subprocess.run(cmd, check=True, cwd=project_root)
		print(f"\n✓ Val(Event {val_event_id}) 训练完成")
		return True
	except subprocess.CalledProcessError as e:
		print(f"\n✗ Val(Event {val_event_id}) 训练失败: {e}")
		return False
	except Exception as e:
		print(f"\n✗ Val(Event {val_event_id}) 训练异常: {e}")
		return False


def main():
	ALL_EVENT_IDS = [1, 2, 3, 4, 6]  # 按顺序进行训练
	
	start_time = datetime.datetime.now()
	print(f"{'='*80}")
	print(f"Day irCNN Stage2 自动化训练启动")
	print(f"开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
	print(f"要处理的验证集事件: {ALL_EVENT_IDS}")
	print(f"{'='*80}\n")
	
	results = {}
	failed_events = []
	
	# 按顺序训练每个事件
	for idx, val_event_id in enumerate(ALL_EVENT_IDS, 1):
		print(f"\n[{idx}/{len(ALL_EVENT_IDS)}] 处理 Val(Event {val_event_id})")
		success = run_training(val_event_id)
		results[val_event_id] = success
		
		if not success:
			failed_events.append(val_event_id)
		
		print(f"当前进度: {idx}/{len(ALL_EVENT_IDS)} ({100*idx//len(ALL_EVENT_IDS)}%)")
	
	# 输出总结
	end_time = datetime.datetime.now()
	duration = end_time - start_time
	
	print(f"\n{'='*80}")
	print(f"训练完成总结")
	print(f"{'='*80}")
	print(f"开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
	print(f"结束时间: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
	print(f"总耗时: {str(duration).split('.')[0]}")
	print(f"\n处理统计:")
	for event_id in ALL_EVENT_IDS:
		status = "✓ 成功" if results[event_id] else "✗ 失败"
		print(f"  Val(Event {event_id}): {status}")
	
	print(f"\n汇总:")
	print(f"  总数: {len(ALL_EVENT_IDS)}")
	print(f"  成功: {len([v for v in results.values() if v])}")
	print(f"  失败: {len(failed_events)}")
	
	if failed_events:
		print(f"\n失败的事件: {failed_events}")
		print(f"请检查上述事件的训练日志进行调试。")
		return 1
	else:
		print(f"\n所有训练均已完成！")
		print(f"结果保存在: Rain_estimate/train_logs1/")
		return 0


if __name__ == '__main__':
	sys.exit(main())

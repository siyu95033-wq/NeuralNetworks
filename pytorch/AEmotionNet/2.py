import sys

sys.path.append("../../")

import yaml
import torch
import numpy as np
from pytorch.common.audio_processor import LibrosaAudioProcessor
from pytorch.common.datasets_parsers.av_parser import AVDBParser
from pytorch.common.group_random_sampler import GroupRandomSampler
from pytorch.common.images_batcher import ImagesBatcher
from pytorch.common.batcher.batch_processor import SimpleBatchProcessor
from models.stp_net import STPNet


def debug():
    print("加载配置...")
    with open("config.yml", encoding='utf-8') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    print("解析数据集...")
    parser = AVDBParser(
        dataset_root=cfg["dataset"]["train"]["local"]["data_root"],
        file_list=cfg["dataset"]["train"]["local"]["file_list"],
        max_num_clips=5,
        max_num_samples=20,
        ungroup=False,
        normalize=True  # 强制归一化
    )

    data = parser.get_data()
    print("\n========== 1. 标签数据检查 ==========")
    print("样本类型:", type(data[0]))
    print("样本数量:", len(data))
    print("第一条样本 valence:", data[0].valence, "arousal:", data[0].arousal)
    print("第一条样本标签范围是否正确 (应在[-1, 1]内):", -1 <= data[0].valence <= 1)

    print("\n准备采样器和音频处理器...")
    sampler = GroupRandomSampler(
        data=data, num_sample_per_classes=1,
        samples_is_randomize=True, step_size_for_samples=1,
    )

    audio_processor = LibrosaAudioProcessor(
        type=cfg["preproc"]["audio"]["type"],
        sampling_rate=cfg["preproc"]["audio"]["sampling_rate"],
        max_wave_value=cfg["preproc"]["audio"]["max_wave_value"],
        sfft=cfg["preproc"]["audio"]["sfft"],
        mel=cfg["preproc"]["audio"]["mel"],
    )

    print("\n开始加载 Batch...")
    batcher = ImagesBatcher(
        queue_size=1, batch_size=2,
        data_sampler=sampler, audio_processor=audio_processor,
        single_epoch=True, cache_data=False, disk_reader_process_num=1,
    )
    batcher.start()

    batch = batcher.next_batch()
    if batch is None:
        print("警告：没有获取到 Batch！")
        return

    bp = SimpleBatchProcessor(use_pin_memory=False, cuda_id=0, use_async=False)

    # 解包返回值
    processed = bp.pre_processing(batch)
    if len(processed) == 2:
        data_tensor, target_tensor = processed
    else:
        data_tensor, target_tensor, _ = processed

    print("\n========== 2. 输入张量检查 ==========")
    print("输入数据 Shape:", data_tensor.shape)
    print("输入数据 dtype:", data_tensor.dtype)
    print("输入数据 最大/最小值:", data_tensor.max().item(), "/", data_tensor.min().item())
    print("目标标签 Shape:", target_tensor.shape)
    print("目标标签 值:\n", target_tensor)

    print("\n========== 3. 模型输出检查 ==========")
    # 【修复】把模型和数据放在同一个设备上
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = STPNet(num_classes=2, depth=18).to(device)
    net.eval()
    with torch.no_grad():
        output = net(data_tensor)

    print("模型输出 Shape:", output.shape)
    print("模型输出 值 (应在 [-1, 1] 之间):\n", output)

    batcher.finish()
    print("\n调试完成。")


if __name__ == "__main__":
    debug()
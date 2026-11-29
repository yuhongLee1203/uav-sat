"""自動取得 ImageNet backbone，初始化視覺投影與完整時序模組。"""
from pathlib import Path
import argparse
import json
import os
import torch
from torchvision import models
from model import PaperMemory, VisualHeads
from runtime import state_dict, state_hash, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2401)
    cfg = json.loads((Path(__file__).parent / 'config.json').read_text())
    backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    backbone.classifier = torch.nn.Identity()
    weights = state_dict(backbone)
    visuals = {city: state_dict(VisualHeads()) for city in cfg['temperatures']}
    memory = PaperMemory(cfg['initial_speed'])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp.pt')
    torch.save(dict(backbone=weights, visual=visuals, memory=state_dict(memory), cfg=cfg,
                    temperatures=cfg['temperatures'], initialization='ImageNet backbone; newly initialized task layers',
                    backbone_feature_contract=dict(backbone_SHA256=state_hash(weights), shared_backbone=True)), temporary)
    os.replace(str(temporary), str(output))
    save_json(str(output) + '.json', dict(initialized=True, backbone='MobileNet_V3_Small_Weights.IMAGENET1K_V1',
                                         task_checkpoint_required=False))
    print('初始化完成：' + str(output), flush=True)


if __name__ == '__main__':
    main()

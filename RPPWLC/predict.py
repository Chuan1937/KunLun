"""
Standalone prediction script for RPPWLC competition.
Loads trained NN models and generates result.json from raw test data.

Usage:
    python predict.py --data_dir ./RPPWLC/test --output ./result.json
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

warnings.filterwarnings('ignore')
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))


def load_config():
    import yaml
    config_path = BASE_DIR / 'configs' / 'data.yaml'
    with open(config_path) as f:
        return yaml.safe_load(f)['data']


def load_models(model_dir, device):
    """Load all fold models from model directory."""
    import yaml
    model_dir = Path(model_dir)
    models = []

    # Find config
    config_path = None
    for cfg_file in ['configs/resunet_transformer.yaml', 'configs/resunet.yaml', 'configs/tcn.yaml']:
        p = BASE_DIR / cfg_file
        if p.exists():
            config_path = p
            break

    if config_path is None:
        raise FileNotFoundError("No model config found")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Get channel names
    base = ['GR', 'PE', 'SP', 'CAL', 'AC', 'DEN', 'CNL', 'RXO', 'RT', 'DEVI', 'BIT']
    derived = ['log_RT', 'log_RXO', 'log_RT_RXO_ratio', 'CAL_minus_BIT', 'DEN_x_CNL']
    angular = ['AZIM_sin', 'AZIM_cos', 'DEVI_sin', 'DEVI_cos']
    depth = ['depth_norm', 'depth_from_top']
    wz = [f'{c}_wz' for c in base]
    masks = [f'{c}_mask' for c in base]
    channel_names = base + derived + angular + depth + wz + masks
    config['model']['in_channels'] = len(channel_names)

    # Load model
    model_name = config['model']['name']
    kwargs = {k: v for k, v in config['model'].items() if k != 'name'}

    if model_name == 'tcn':
        from src.models.tcn import TCNModel
        ModelClass = TCNModel
    elif model_name == 'resunet1d':
        from src.models.resunet1d import ResUNet1D
        ModelClass = ResUNet1D
    elif model_name == 'resunet_transformer':
        from src.models.resunet_transformer import ResUNetTransformer
        ModelClass = ResUNetTransformer
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Load fold checkpoints
    for fold_idx in range(5):
        ckpt_path = model_dir / f'fold{fold_idx}_best.pt'
        if not ckpt_path.exists():
            continue
        model = ModelClass(**kwargs)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        model.to(device)
        model.eval()
        models.append(model)

    return models, channel_names, config


def main():
    parser = argparse.ArgumentParser(description='RPPWLC Neural Network Prediction')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to test data directory')
    parser.add_argument('--output', type=str, required=True, help='Output result.json path')
    parser.add_argument('--model_dir', type=str, default=None, help='Model directory')
    args = parser.parse_args()

    test_dir = Path(args.data_dir)
    output_path = Path(args.output)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Find model directory
    if args.model_dir:
        model_dir = Path(args.model_dir)
    else:
        # Auto-find best model directory
        exp_base = BASE_DIR / 'experiments'
        candidates = sorted(exp_base.glob('*/fold0_best.pt'))
        if not candidates:
            # Fallback: models/ directory
            candidates = sorted((BASE_DIR / 'models').glob('fold0_best.pt'))
        if candidates:
            model_dir = candidates[0].parent
        else:
            print("ERROR: No trained models found!")
            sys.exit(1)

    print(f"Loading models from {model_dir}")
    models, channel_names, model_config = load_models(model_dir, device)
    print(f"  Loaded {len(models)} fold models")
    print(f"  Channel count: {len(channel_names)}")

    if not models:
        print("ERROR: No models loaded!")
        sys.exit(1)

    # Load test data
    data_config = load_config()
    from src.preprocessing import clean_and_prepare, load_well

    test_files = sorted(test_dir.glob('*.txt'))
    print(f"  Test wells: {len(test_files)}")

    # Inference
    from src.inference import infer_well
    from src.postprocess import apply_postprocess

    # Load thresholds if available
    thresholds = {'POR': 0.5, 'PERM': 0.5, 'SW': 0.5}
    thresh_path = BASE_DIR / 'artifacts' / 'gate_thresholds.json'
    if not thresh_path.exists():
        thresh_path = model_dir / 'gate_thresholds.json'
    if thresh_path.exists():
        with open(thresh_path) as f:
            thresholds = json.load(f)

    window = model_config['training']['window']
    stride = model_config['training']['stride']

    result_data = []
    for test_file in tqdm(test_files, desc="Inference", ncols=80):
        log_id = test_file.stem
        df = load_well(test_file)
        well_data = clean_and_prepare(df, data_config, has_targets=False)

        # Average predictions across fold models
        all_preds = None
        for model in models:
            preds = infer_well(model, well_data, channel_names,
                              window=window, stride=stride, device=device)
            if all_preds is None:
                all_preds = {k: v.copy() for k, v in preds.items()}
            else:
                for k in all_preds:
                    all_preds[k] += preds[k]
        for k in all_preds:
            all_preds[k] /= len(models)

        # Apply thresholds and snap boundaries
        final = apply_postprocess(all_preds, thresholds)

        # Build JSON predictions
        depth = well_data['depth']
        predictions = []
        for i in range(len(depth)):
            predictions.append({
                "depth": float(depth[i]),
                "POR": float(final['POR'][i]),
                "PERM": float(final['PERM'][i]),
                "SW": float(final['SW'][i]),
            })
        result_data.append({"logId": log_id, "predictions": predictions})

    # Build result.json
    result = {
        "modelId": "",
        "modelName": "RPPWLC_NN_v1",
        "version": "1.0",
        "resultData": result_data,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    total = sum(len(r['predictions']) for r in result_data)
    print(f"Saved {len(result_data)} wells, {total} predictions -> {output_path}")


if __name__ == '__main__':
    main()

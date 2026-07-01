from types import SimpleNamespace
import copy
import math
import random
import pandas as pd
from collections import defaultdict
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from thematic_snapshots import build_episode_snapshot_containers
from graph_to_pyg_featureAware import (
    episode_snapshot_list_to_pyg,
    build_context_index_mappings,
    build_global_node_type_to_idx,
    build_global_edge_type_to_idx,
)
from models.spatiotemporal import SpatioTemporalModel


def group_snapshots_by_territory(snapshots):
    grouped = defaultdict(list)
    for snapshot in snapshots:
        grouped[snapshot.territory_id].append(snapshot)
    return grouped



def build_territory_batch(snapshot_groups, territory_ids, device):
    batch_snapshots = []
    for territory_id in territory_ids:
        territory_snaps = snapshot_groups[territory_id]
        for snapshot in territory_snaps:
            batch_snapshots.append(snapshot.to(device))
    return batch_snapshots



def iterate_territory_batches(snapshot_groups, territory_ids, batch_size, shuffle=False):
    ordered_ids = list(territory_ids)
    if shuffle:
        np.random.shuffle(ordered_ids)

    num_batches = max(1, math.ceil(len(ordered_ids) / batch_size))
    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(len(ordered_ids), start + batch_size)
        batch_territories = ordered_ids[start:end]
        if batch_territories:
            yield batch_territories


def train_spatiotemporal(train_snapshots, val_snapshots, args, device):
    input_dim = train_snapshots[0].num_node_features
    model = SpatioTemporalModel(input_dim, args.hidden_dim, args.output_dim, args).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_groups = group_snapshots_by_territory(train_snapshots)
    train_territory_ids = sorted(train_groups.keys())

    val_groups = group_snapshots_by_territory(val_snapshots) if len(val_snapshots) > 0 else {}
    val_territory_ids = sorted(val_groups.keys()) if len(val_snapshots) > 0 else []

    train_losses = []
    val_losses = []
    val_accuracies = []
    best_val_loss = float("inf")
    best_model = None

    for epoch in range(args.epochs):
        model.train()
        batch_losses = []

        for batch_territories in iterate_territory_batches(
            train_groups,
            train_territory_ids,
            args.batch_size,
            shuffle=True,
        ):
            optimizer.zero_grad()

            batch_snapshots = build_territory_batch(train_groups, batch_territories, device)
            model_output = model(batch_snapshots)

            train_loss = model.loss(model_output)
            train_loss.backward()
            optimizer.step()

            batch_losses.append(train_loss.item())

        train_loss_value = float(np.mean(batch_losses)) if batch_losses else float("nan")
        train_losses.append(train_loss_value)

        if len(val_snapshots) > 0:
            val_loss_value, val_acc = evaluate_spatiotemporal(val_snapshots, model, device, batch_size=args.batch_size)
        else:
            val_loss_value, val_acc = float("nan"), float("nan")

        val_losses.append(val_loss_value)
        val_accuracies.append(val_acc)

        print(
            f"Epoch {epoch + 1}/{args.epochs} - "
            f"Train Loss: {train_loss_value:.6f} - "
            f"Val Loss: {val_loss_value:.6f} - "
            f"Val Acc: {val_acc:.6f}"
        )

        if len(val_snapshots) > 0:
            if val_loss_value < best_val_loss:
                best_val_loss = val_loss_value
                best_model = copy.deepcopy(model)
        else:
            best_model = copy.deepcopy(model)

    return model, best_model, train_losses, val_losses, val_accuracies


def test_spatiotemporal(test_snapshots, test_model, device, save_model_preds=False, model_name=None, batch_size=8):
    test_model.eval()

    test_groups = group_snapshots_by_territory(test_snapshots)
    test_territory_ids = sorted(test_groups.keys())

    all_preds = []
    all_labels = []
    all_territory_ids = []

    with torch.no_grad():
        for batch_territories in iterate_territory_batches(
            test_groups,
            test_territory_ids,
            batch_size,
            shuffle=False,
        ):
            batch_snapshots = build_territory_batch(test_groups, batch_territories, device)
            model_output = test_model(batch_snapshots)

            logits = model_output["logits"]
            labels = model_output["labels"]
            preds = logits.argmax(dim=1)

            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_territory_ids.extend(model_output["territory_ids"])

    preds_cpu = torch.cat(all_preds, dim=0) if all_preds else torch.empty(0, dtype=torch.long)
    labels_cpu = torch.cat(all_labels, dim=0) if all_labels else torch.empty(0, dtype=torch.long)

    correct = preds_cpu.eq(labels_cpu).sum().item()
    total = labels_cpu.size(0)
    acc = correct / total if total > 0 else 0.0

    if save_model_preds:
        print("Saving model predictions for", model_name)
        df = pd.DataFrame({
            "territory_id": all_territory_ids,
            "pred": preds_cpu.numpy(),
            "label": labels_cpu.numpy(),
        })
        out_name = f"spatiotemporal-{model_name}-predictions.csv" if model_name else "spatiotemporal-predictions.csv"
        df.to_csv(out_name, index=False)

    return acc, preds_cpu, labels_cpu


def evaluate_spatiotemporal(eval_snapshots, eval_model, device, batch_size=8):
    eval_model.eval()

    eval_groups = group_snapshots_by_territory(eval_snapshots)
    eval_territory_ids = sorted(eval_groups.keys())

    batch_losses = []
    total_correct = 0
    total_examples = 0

    with torch.no_grad():
        for batch_territories in iterate_territory_batches(
            eval_groups,
            eval_territory_ids,
            batch_size,
            shuffle=False,
        ):
            batch_snapshots = build_territory_batch(eval_groups, batch_territories, device)
            model_output = eval_model(batch_snapshots)

            loss = eval_model.loss(model_output).item()
            logits = model_output["logits"]
            labels = model_output["labels"]
            preds = logits.argmax(dim=1)

            batch_losses.append(loss)
            total_correct += preds.eq(labels).sum().item()
            total_examples += labels.size(0)

    mean_loss = float(np.mean(batch_losses)) if batch_losses else float("nan")
    acc = total_correct / total_examples if total_examples > 0 else 0.0

    return mean_loss, acc


def split_snapshots_by_territory(snapshots, train_ratio=0.7, val_ratio=0.1, seed=42):
    territory_ids = sorted({snapshot.territory_id for snapshot in snapshots})
    rng = np.random.default_rng(seed)
    shuffled = territory_ids.copy()
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = max(1, int(n_total * train_ratio))
    n_val = max(1, int(n_total * val_ratio))

    # keep at least one territory for test when possible
    if n_train + n_val >= n_total and n_total >= 3:
        n_val = max(1, n_total - n_train - 1)
    elif n_train + n_val >= n_total and n_total == 2:
        n_val = 0

    train_territories = set(shuffled[:n_train])
    val_territories = set(shuffled[n_train:n_train + n_val])
    test_territories = set(shuffled[n_train + n_val:])

    train_snapshots = [s for s in snapshots if s.territory_id in train_territories]
    val_snapshots = [s for s in snapshots if s.territory_id in val_territories]
    test_snapshots = [s for s in snapshots if s.territory_id in test_territories]

    return (
        train_snapshots,
        val_snapshots,
        test_snapshots,
        train_territories,
        val_territories,
        test_territories,
    )


def main():
    spring_ttl_paths = [
        "./dataset/EnvironmentalDynamics-Spring-Fribourg-tracesKG.ttl",
        "./dataset/EnvironmentalDynamics-Spring-Evian-tracesKG.ttl",
        "./dataset/EnvironmentalDynamics-Spring-GrandGeneve-tracesKG.ttl",
    ]

    spring_records = []
    for ttl_path in spring_ttl_paths:
        spring_containers = build_episode_snapshot_containers(
            ttl_path=ttl_path,
            verbose=False,
        )
        dataset_records = spring_containers["flat_snapshots"]
        spring_records.extend(dataset_records)
        print(f"Loaded {len(dataset_records)} Spring snapshots from {ttl_path}")

    print("All Spring snapshots created.")

    all_records = spring_records

    context_index_mappings = build_context_index_mappings(all_records)
    global_node_type_to_idx = build_global_node_type_to_idx(all_records)
    global_edge_type_to_idx = build_global_edge_type_to_idx(all_records)

    spring_pyg_data, _, _, _, _ = episode_snapshot_list_to_pyg(
        spring_records,
        context_index_mappings=context_index_mappings,
        global_node_type_to_idx=global_node_type_to_idx,
        global_edge_type_to_idx=global_edge_type_to_idx,
        territory_class_mapping=None,
    )

    print(spring_pyg_data[10])
    print("------------------------------------------------------------------------")
    torch.set_printoptions(
        threshold=10_000_000,  # very large
        linewidth=200,
        precision=4,
        sci_mode=False
    )

    print(spring_pyg_data[10].x[spring_pyg_data[10].territory_local_index])



    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    feature_dims = sorted({int(data.x.shape[1]) for data in spring_pyg_data})
    print("Feature dimensions present across snapshots:", feature_dims)

    num_relations = int(max(int(data.edge_attr.max().item()) for data in spring_pyg_data) + 1)
    num_territory_contexts = int(max(int(data.territory_context_index) for data in spring_pyg_data) + 1)
    num_theme_contexts = int(max(int(data.theme_context_index) for data in spring_pyg_data) + 1)
    num_episode_contexts = int(max(int(data.episode_context_index) for data in spring_pyg_data) + 1)

    args = SimpleNamespace(
            model_type="RGCN",
            num_layers=3,
            num_relations=num_relations,
            context_dim=16,
            dropout=0.1,
            num_territory_contexts=num_territory_contexts,
            num_theme_contexts=num_theme_contexts,
            num_episode_contexts=num_episode_contexts,
            use_context_embeddings=False,
            time_hidden_dim=32,
            time_scale=180.0,
            transformer_heads=2,
            transformer_layers=2,
            transformer_ff_hidden_dim=64,
            hidden_dim=96,
            output_dim=8,
            lr=1e-3,
            weight_decay=1e-4,
            epochs=100,
            batch_size=32,
        )

    print("Number of relations:", num_relations)
    print("Number of territory contexts:", num_territory_contexts)
    print("Number of theme contexts:", num_theme_contexts)
    print("Number of episode contexts:", num_episode_contexts)
    print("Number of training snapshots:", len(spring_pyg_data))

    (
        train_snapshots,
        val_snapshots,
        test_snapshots,
        train_territories,
        val_territories,
        test_territories,
    ) = split_snapshots_by_territory(
        spring_pyg_data,
        train_ratio=0.7,
        val_ratio=0.15,
        seed=42,
    )

    print("Number of train territories:", len(train_territories))
    print("Number of val territories:", len(val_territories))
    print("Number of test territories:", len(test_territories))
    print("Number of train snapshots:", len(train_snapshots))
    print("Number of val snapshots:", len(val_snapshots))
    print("Number of test snapshots:", len(test_snapshots))

    model, best_model, train_losses, val_losses, val_accuracies = train_spatiotemporal(
        train_snapshots,
        val_snapshots,
        args,
        device,
    )

    print("Training completed.")
    print("Minimum training loss:", min(train_losses))
    if len(val_losses) > 0:
        print("Minimum validation loss:", min(val_losses))
        valid_val_accs = [x for x in val_accuracies if not np.isnan(x)]
        if valid_val_accs:
            print("Best validation accuracy:", max(valid_val_accs))

    test_acc, preds, labels = test_spatiotemporal(
        test_snapshots,
        best_model,
        device,
        save_model_preds=True,
        model_name="spring-train_test-split-by-territory",
        batch_size=args.batch_size,
    )
    print(f"Spring held-out territory test accuracy: {test_acc:.6f}")
    print (preds)
    print(labels)

    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="training loss")
    if len(val_losses) > 0:
        plt.plot(val_losses, label="validation loss")
    plt.title("Spatiotemporal Model Training / Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
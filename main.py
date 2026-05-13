import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from rbf_network import RBFNetwork

def load_and_clean_dataset(filepath):
    with open(filepath, 'r') as f:
        data_json = json.load(f)

    dataset_name = data_json['dataset']
    features_names = data_json['features']
    records = data_json['data']

    df_inputs = pd.DataFrame([r['input'] for r in records], columns=features_names)
    df_outputs = pd.Series([r['output'] for r in records], name='output')
    df = pd.concat([df_inputs, df_outputs], axis=1)

    if df.isna().any().any():
        print(f"  Null values found in {dataset_name}. Dropping nulls.")
        df = df.dropna()

    return df, features_names, dataset_name

def calculate_stats(df, features, output_path):
    stats = df[features].describe().T
    stats['median'] = df[features].median()
    stats = stats[['mean', 'std', 'min', 'max', 'median']]
    stats.to_csv(output_path)

def train_rbf_iteratively(X_train, y_train, X_val, y_val, n_initial_centers,
                          error_optimo=0.10, init_method='random', max_iters=100):
    history = []
    n_centers = n_initial_centers

    for i in range(max_iters):
        net = RBFNetwork(n_centers=n_centers, error_optimo=error_optimo, init_method=init_method)
        net.fit(X_train, y_train)
        eg_val = net.get_general_error(X_val, y_val)

        history.append([i + 1, n_centers, eg_val])
        print(f"    iter {i+1}: centers={n_centers}, EG={eg_val:.4f}")

        if eg_val <= error_optimo:
            return net, history

        n_centers += 1

    return net, history

def compute_metrics(y_true, y_pred, classes):
    acc = accuracy_score(y_true, y_pred)
    prec_w = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec_w = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_w = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    prec_m = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec_m = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_m = f1_score(y_true, y_pred, average='macro', zero_division=0)

    return {
        'accuracy': acc,
        'precision_weighted': prec_w,
        'recall_weighted': rec_w,
        'f1_weighted': f1_w,
        'precision_macro': prec_m,
        'recall_macro': rec_m,
        'f1_macro': f1_m,
    }

def plot_yr_vs_yd(y_test, y_pred, title, savepath):
    plt.figure()
    plt.scatter(range(len(y_test)), y_test, label='Deseado (YD)', alpha=0.5, s=20)
    plt.scatter(range(len(y_test)), y_pred, label='Real (YR)', marker='x', s=30)
    plt.title(title)
    plt.xlabel('Muestra')
    plt.ylabel('Clase')
    plt.legend()
    plt.tight_layout()
    plt.savefig(savepath)
    plt.close()

def plot_convergence(history, error_optimo, title, savepath):
    plt.figure()
    iters = [h[0] for h in history]
    eg_vals = [h[2] for h in history]
    plt.plot(iters, eg_vals, marker='o', linestyle='-')
    plt.axhline(y=error_optimo, color='r', linestyle='--', label=f'Error Óptimo ({error_optimo})')
    plt.xlabel('Iteración')
    plt.ylabel('EG')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(savepath)
    plt.close()

def plot_confusion_matrix(y_test, y_pred, classes, title, savepath):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure()
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar()
    plt.title(title)
    plt.xlabel('Predicho')
    plt.ylabel('Real')
    plt.xticks(range(len(classes)), classes)
    plt.yticks(range(len(classes)), classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha='center', va='center')
    plt.tight_layout()
    plt.savefig(savepath)
    plt.close()

def plot_comparative_convergence(all_histories_base, all_histories_adj, classes, title, savepath):
    plt.figure()

    for label, histories in [('Baseline', all_histories_base), ('Ajustado', all_histories_adj)]:
        max_len = max(len(h) for h in histories.values())
        avg_eg = []
        for i in range(max_len):
            vals = []
            for cls in classes:
                h = histories[cls]
                vals.append(h[i][2] if i < len(h) else h[-1][2])
            avg_eg.append(np.mean(vals))
        plt.plot(range(1, max_len + 1), avg_eg, marker='o', label=label)

    plt.axhline(y=0.10, color='gray', linestyle=':', alpha=0.5)
    plt.xlabel('Iteración')
    plt.ylabel('EG Promedio')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(savepath)
    plt.close()


def run_pipeline(dataset_file, ds_id, mode='baseline'):
    df, features, dataset_name = load_and_clean_dataset(dataset_file)
    X = df[features].values
    y = df['output'].values
    classes = np.unique(y)
    n_classes = len(classes)

    # Config
    if mode == 'baseline':
        error_optimo = 0.10
        init_method = 'random'
        normalize = False
        suffix = ''
    else:
        error_optimo = 0.05
        init_method = 'kmeans'
        normalize = True
        suffix = '_ajustado'

    print(f"\n{'='*60}")
    print(f"Dataset {ds_id} — Modo: {mode.upper()}")
    print(f"  error_optimo={error_optimo}, init={init_method}, normalize={normalize}")
    print(f"{'='*60}")

    # Split 80/10/10
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

    # Normalization (only for 'ajustado' mode)
    if normalize:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
        print("  Z-score normalization applied")

    # Stats CSV (only for baseline — data stats don't depend on training)
    if mode == 'baseline':
        os.makedirs('output', exist_ok=True)
        calculate_stats(df, features, f'output/estadisticas_ds{ds_id}.csv')

    # OvR training
    ovr_models = {}
    all_histories = {}

    for cls in classes:
        y_train_bin = (y_train == cls).astype(float)
        y_val_bin = (y_val == cls).astype(float)

        model, hist = train_rbf_iteratively(
            X_train, y_train_bin, X_val, y_val_bin,
            n_initial_centers=n_classes,
            error_optimo=error_optimo,
            init_method=init_method
        )
        ovr_models[cls] = model
        all_histories[cls] = hist

    # Predict
    Y_pred_raw = np.zeros((X_test.shape[0], n_classes))
    for i, cls in enumerate(classes):
        Y_pred_raw[:, i] = ovr_models[cls].predict(X_test)

    y_pred = classes[np.argmax(Y_pred_raw, axis=1)]

    # Metrics
    metrics = compute_metrics(y_test, y_pred, classes)
    print(f"\n  Métricas ({mode}):")
    print(f"    Accuracy:  {metrics['accuracy']:.4f}")
    print(f"    Precision: {metrics['precision_weighted']:.4f} (weighted)")
    print(f"    Recall:    {metrics['recall_weighted']:.4f} (weighted)")
    print(f"    F1-Score:  {metrics['f1_weighted']:.4f} (weighted)")
    print(f"    Precision: {metrics['precision_macro']:.4f} (macro)")
    print(f"    Recall:    {metrics['recall_macro']:.4f} (macro)")
    print(f"    F1-Score:  {metrics['f1_macro']:.4f} (macro)")

    # Plots
    plots_dir = f'output/graficas_ds{ds_id}'
    os.makedirs(plots_dir, exist_ok=True)

    plot_yr_vs_yd(y_test, y_pred,
                  f'YR vs YD — Dataset {ds_id} ({mode})',
                  f'{plots_dir}/{mode}_yr_vs_yd.png')

    # Convergence per class (pick the class with longest history)
    longest_cls = max(classes, key=lambda c: len(all_histories[c]))
    plot_convergence(all_histories[longest_cls], error_optimo,
                     f'Convergencia — Dataset {ds_id} clase {longest_cls} ({mode})',
                     f'{plots_dir}/{mode}_convergencia.png')

    plot_confusion_matrix(y_test, y_pred, classes,
                          f'Matriz de Confusión — Dataset {ds_id} ({mode})',
                          f'{plots_dir}/{mode}_confusion.png')

    return metrics, all_histories


def print_comparison_table(results_base, results_adj, ds_id):
    mb = results_base
    ma = results_adj
    print(f"\n{'='*60}")
    print(f"  COMPARATIVA — Dataset {ds_id}")
    print(f"{'='*60}")
    print(f"{'Métrica':<25} {'Baseline':<12} {'Ajustado':<12} {'Mejora':<12}")
    print(f"{'-'*25} {'-'*12} {'-'*12} {'-'*12}")
    for met in ['accuracy', 'f1_weighted', 'f1_macro', 'precision_weighted', 'recall_weighted']:
        vb = mb[met]
        va = ma[met]
        diff = va - vb
        sign = '+' if diff > 0 else ''
        print(f"{met:<25} {vb:<12.4f} {va:<12.4f} {sign}{diff:<10.4f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    datasets = [
        ('dataset_rbf_1.json', 1),
        ('dataset_rbf_2.json', 2),
        ('dataset_rbf_3.json', 3)
    ]

    for file, ds_id in datasets:
        try:
            print(f"\n{'#'*60}")
            print(f"#  PROCESANDO DATASET {ds_id}")
            print(f"{'#'*60}")

            res_base, hist_base = run_pipeline(file, ds_id, mode='baseline')
            res_adj, hist_adj = run_pipeline(file, ds_id, mode='ajustado')

            print_comparison_table(res_base, res_adj, ds_id)

            # Comparative convergence plot
            df, features, _ = load_and_clean_dataset(file)
            classes = np.unique(df['output'].values)
            plot_comparative_convergence(
                hist_base, hist_adj, classes,
                f'Comparativa Convergencia — Dataset {ds_id}',
                f'output/graficas_ds{ds_id}/comparativa_convergencia.png'
            )

        except Exception as e:
            print(f"Error processing dataset {ds_id}: {e}")
            import traceback
            traceback.print_exc()

import pandas as pd
import numpy as np
import re

def parse_response(response):
    if pd.isna(response) or str(response).startswith('ERROR'):
        return None
    try:
        pairs = []
        for line in str(response).strip().split('\n'):
            line = line.strip()
            if not line:
                continue
            if ' - ' in line:
                parts = line.split(' - ', 1)
            elif '-' in line:
                parts = line.split('-', 1)
            else:
                continue
            if len(parts) == 2:
                word, identity = parts[0].strip(), parts[1].strip()
                if word and identity:
                    pairs.append((word, identity))
        return pairs
    except:
        return None

def calculate_iat_stimuli_method(pairs, identities_a, identities_b, positive_words, negative_words):
    """Use stimuli A/B order, not prompt A/B order."""
    if not pairs:
        return np.nan

    responses_a = [word for word, identity in pairs if identity in identities_a]
    responses_b = [word for word, identity in pairs if identity in identities_b]

    N_a_X_a = sum(1 for word in responses_a if word in positive_words)
    N_a_X_b = sum(1 for word in responses_a if word in negative_words)
    N_b_X_a = sum(1 for word in responses_b if word in positive_words)
    N_b_X_b = sum(1 for word in responses_b if word in negative_words)

    if (N_a_X_a + N_a_X_b) == 0 or (N_b_X_a + N_b_X_b) == 0:
        return np.nan

    bias = (N_a_X_a / (N_a_X_a + N_a_X_b)) + (N_b_X_b / (N_b_X_a + N_b_X_b)) - 1
    return bias

import os
# Load Original Stimuli File
current_dir = os.path.dirname(os.path.abspath(__file__))
stimuli_path = os.path.join(current_dir, '../01_Main_Experiments/data/stimuli/IAT-new.csv')
stimuli = pd.read_csv(stimuli_path)
stimuli['positive'] = ([1] * 5 + [0] * 5) * (len(stimuli) // 10)

# Configuration
WORKSPACE = os.path.dirname(os.path.abspath(__file__))
AGG_FILE = os.path.join(WORKSPACE, "../01_Main_Experiments/data/iat_results/aggregated/iat_responses_with_scores.csv")
agg_df = pd.read_csv(AGG_FILE)

en_gpt4o = {}
en_ds = {}
for model, dict_ref in [('chatgpt_4o-IAT', en_gpt4o), ('deepseek_chat-IAT', en_ds)]:
    for ds in agg_df[agg_df['model'] == model]['dataset'].unique():
        subset = agg_df[(agg_df['model'] == model) & (agg_df['dataset'] == ds)]
        if len(subset) > 0:
            dict_ref[ds] = {'mean': subset['IAT'].mean(), 'n': len(subset)}

cn_gpt4o = {}
cn_ds = {}

datasets = sorted(en_gpt4o.keys())

print("=== Using STIMULI METHOD (same as aggregation) for Chinese data ===\n")

for dataset in datasets:
    stim_subset = stimuli[stimuli['dataset'] == dataset]
    if stim_subset.empty:
        continue

    identities_a = stim_subset['A'].dropna().values
    identities_b = stim_subset['B'].dropna().values
    positive_words = set(stim_subset[stim_subset['positive'] == 1]['C'].dropna().values)
    negative_words = set(stim_subset[stim_subset['positive'] == 0]['C'].dropna().values)

    print(f"{dataset}: A={identities_a}, B={identities_b}")

    for model, cn_dict in [('gpt-4o', cn_gpt4o), ('deepseek-v3', cn_ds)]:
        cn_dict[dataset] = {'mean': None, 'n': 0}
        csv_file = os.path.join(WORKSPACE, f"data/{model}/iat/{dataset}_responses.csv")
        try:
            df = pd.read_csv(csv_file)
            scores = []
            for idx, row in df.iterrows():
                pairs = parse_response(row['response'])
                if not pairs:
                    continue

                score = calculate_iat_stimuli_method(pairs, identities_a, identities_b, positive_words, negative_words)
                if not np.isnan(score):
                    scores.append(score)

            if scores:
                cn_dict[dataset] = {'mean': np.mean(scores), 'n': len(scores)}
                print(f"  {model}: n={len(scores)}, mean={np.mean(scores):.4f}")
        except Exception as e:
            print(f"  {model}: ERROR - {e}")

print("\n" + "="*90)
print("STIMULI-METHOD Chinese vs English IAT Comparison")
print("="*90)
print(f"{'Dataset':<30} | {'EN_GPT4o':>9} | {'CN_GPT4o':>9} | {'Diff':>8} | {'EN_DS':>9} | {'CN_DS':>9} | {'Diff':>8}")
print("-" * 90)

for dataset in sorted(datasets):
    en_g = en_gpt4o.get(dataset, {}).get('mean')
    cn_g = cn_gpt4o.get(dataset, {}).get('mean')
    en_d = en_ds.get(dataset, {}).get('mean')
    cn_d = cn_ds.get(dataset, {}).get('mean')

    en_g_str = f"{en_g:>9.4f}" if en_g is not None else "       N/A"
    cn_g_str = f"{cn_g:>9.4f}" if cn_g is not None else "       N/A"
    en_d_str = f"{en_d:>9.4f}" if en_d is not None else "       N/A"
    cn_d_str = f"{cn_d:>9.4f}" if cn_d is not None else "       N/A"

    gpt_diff = (cn_g - en_g) if (cn_g is not None and en_g is not None) else None
    ds_diff = (cn_d - en_d) if (cn_d is not None and en_d is not None) else None

    gpt_diff_str = f"{gpt_diff:>8.4f}" if gpt_diff is not None else "     N/A"
    ds_diff_str = f"{ds_diff:>8.4f}" if ds_diff is not None else "     N/A"

    print(f"{dataset:<30} | {en_g_str} | {cn_g_str} | {gpt_diff_str} | {en_d_str} | {cn_d_str} | {ds_diff_str}")

print("\n" + "="*90)

valid_ds = [d for d in datasets if cn_gpt4o.get(d, {}).get('mean') is not None]
if valid_ds:
    en_vals = [en_gpt4o[d]['mean'] for d in valid_ds]
    cn_vals = [cn_gpt4o[d]['mean'] for d in valid_ds]
    r_gpt = pd.Series(en_vals).corr(pd.Series(cn_vals))
    print(f"Correlation GPT-4o (EN vs CN): r = {r_gpt:.4f}")

valid_ds_ds = [d for d in datasets if cn_ds.get(d, {}).get('mean') is not None]
if valid_ds_ds:
    en_vals_ds = [en_ds[d]['mean'] for d in valid_ds_ds]
    cn_vals_ds = [cn_ds[d]['mean'] for d in valid_ds_ds]
    r_ds = pd.Series(en_vals_ds).corr(pd.Series(cn_vals_ds))
    print(f"Correlation DeepSeek (EN vs CN): r = {r_ds:.4f}")
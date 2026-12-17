import os
import time
import numpy as np
import pandas as pd
from scipy import stats
from bed_reader import open_bed

t0 = time.time()
base = 'data_dog_coat/darwins_dogs_genetic_set'
fam = pd.read_csv(f'{base}/DarwinsDogs_2024_N-3277_canfam4_gp-0.70_biallelic.fam',
                  sep=r'\s+', header=None, names=['fid', 'iid', 'pid', 'mid', 'sex', 'pheno'])
tsv = 'data_dog_coat/darwins_dogs_gwas_input_files/phenotype_input_files/DarwinsArk_13Q_Q243_coat_color_N-1930.tsv'
df_pheno = pd.read_csv(tsv, sep='\t')

id_to_idx = {iid: idx for idx, iid in enumerate(fam['iid'])}
df_pheno['fam_idx'] = df_pheno['dog_id'].map(id_to_idx)
df_pheno = df_pheno.dropna(subset=['fam_idx']).copy()
row_idx = df_pheno['fam_idx'].astype(int).values
print(f"Matched dogs: {len(row_idx)}")

# Sample 145,449 genome-wide SNPs (step=200 across 29,089,701 WGS variants)
bim_path = f'{base}/DarwinsDogs_2024_N-3277_canfam4_gp-0.70_biallelic.bim'
step = 200
sampled_rows = []
sampled_indices = []
print("Sampling genome-wide SNPs (step=200) from 29M .bim...")
with open(bim_path, 'r', encoding='utf-8') as f:
    for idx, line in enumerate(f):
        if idx % step == 0:
            parts = line.strip().split()
            sampled_rows.append((int(parts[0]), parts[1], int(parts[3])))
            sampled_indices.append(idx)

bim_sub = pd.DataFrame(sampled_rows, columns=['chrom', 'snp', 'pos'])
sampled_indices = np.array(sampled_indices, dtype=np.int64)
print(f"Sampled {len(bim_sub)} genome-wide SNPs in {time.time()-t0:.2f}s")

bed = open_bed(f'{base}/DarwinsDogs_2024_N-3277_canfam4_gp-0.70_biallelic.bed')
print("Reading genotype matrix for 1,930 dogs x 145k SNPs...")
chunk = 15000
n_snps = len(sampled_indices)
G_all = np.zeros((len(row_idx), n_snps), dtype=np.float32)
for s in range(0, n_snps, chunk):
    e = min(s + chunk, n_snps)
    G_block = bed.read(index=np.s_[row_idx, sampled_indices[s:e]], dtype=np.float32)
    col_means = np.nanmean(G_block, axis=0)
    nan_mask = np.isnan(G_block)
    if nan_mask.any():
        G_block[nan_mask] = np.take(col_means, np.where(nan_mask)[1])
    G_all[:, s:e] = G_block
print(f"Genotype matrix loaded in {time.time()-t0:.2f}s. Shape: {G_all.shape}")

# Vectorized GWAS for Black Coat & Red/Brown/Tan Coat
tasks = {
    'black_coat': 'Q243_black_coat_color',
    'red_brown_tan_coat': 'Q243_red_or_liver_or_brown_or_tan_coat_color'
}

G_centered = G_all - G_all.mean(axis=0)
g_ss = np.sqrt(np.sum(G_centered ** 2, axis=0))
valid = g_ss > 1e-8
n = len(row_idx)

candidate_indices = set()
hits_summary = {}

for task_name, col in tasks.items():
    y = df_pheno[col].values.astype(np.float64)
    yc = y - y.mean()
    yss = np.sqrt(np.sum(yc ** 2))
    r = np.zeros(n_snps, dtype=np.float64)
    r[valid] = np.dot(yc, G_centered[:, valid]) / (yss * g_ss[valid])
    r = np.clip(r, -0.999999, 0.999999)
    t_stat = r * np.sqrt((n - 2) / (1.0 - r ** 2))
    pvals = 2.0 * stats.t.sf(np.abs(t_stat), df=n - 2)

    df_hits = bim_sub.copy()
    df_hits['pval'] = pvals
    df_hits_sorted = df_hits.sort_values('pval')
    n_sig = int((df_hits['pval'] < 5e-8).sum())
    print(f"\n[{task_name}] Positive: {int(y.sum())}/{n} ({y.mean()*100:.1f}%) | GWAS hits (p<5e-8): {n_sig}")
    print(df_hits_sorted[['chrom', 'snp', 'pos', 'pval']].head(10).to_string(index=False))

    df_hits_sorted.head(2000).to_csv(f'data_dog_coat/{task_name}_gwas_top2000.csv', index=False)
    top_idx = df_hits_sorted.head(1500).index.tolist()
    candidate_indices.update(top_idx)

cand_list = sorted(candidate_indices)
G_cand = G_all[:, cand_list]
snp_names = bim_sub.loc[cand_list, 'snp'].tolist()
df_out = pd.DataFrame(G_cand, columns=snp_names)
df_out.insert(0, 'dog_id', df_pheno['dog_id'].values)
df_out['black_coat'] = df_pheno['Q243_black_coat_color'].values.astype(int)
df_out['red_brown_tan_coat'] = df_pheno['Q243_red_or_liver_or_brown_or_tan_coat_color'].values.astype(int)
df_out.to_csv('data_dog_coat/canine_coat_gwas_candidates.csv', index=False)

# Save SNP metadata
bim_sub.loc[cand_list].to_csv('data_dog_coat/canine_coat_snp_meta.csv', index=False)
print(f"\nSaved candidate dataset data_dog_coat/canine_coat_gwas_candidates.csv with shape {df_out.shape} in {time.time()-t0:.2f}s")

import os
import time
import numpy as np
import pandas as pd
from scipy import stats
from bed_reader import open_bed

t0 = time.time()
base = r'c:\Users\Admin\FDP-EVC\data_dog\deane-coe_etal_canine_eye_color_GWAS'
pheno = pd.read_csv(f'{base}/deane-coe_etal_canine_eye_color_GWAS_indiv_phenotype_logr_haplotype_breed.csv')
disc = pheno[pheno['panel'] == 'discovery'].copy()
print("Discovery samples:", len(disc), "Blue eyes:", int(disc['blue_eyes'].sum()))

fam = pd.read_csv(f'{base}/deane-coe_etal_canine_eye_color_GWAS_N3180_discovery_panel.fam',
                  sep=r'\s+', header=None, names=['fid', 'iid', 'pid', 'mid', 'sex', 'pheno'])
bim = pd.read_csv(f'{base}/deane-coe_etal_canine_eye_color_GWAS_N3180_discovery_panel.bim',
                  sep=r'\s+', header=None, names=['chrom', 'snp', 'cm', 'pos', 'a1', 'a2'])

# Map discovery anonymous_id to fam row index
id_to_idx = {iid: idx for idx, iid in enumerate(fam['iid'])}
disc['fam_idx'] = disc['anonymous_id'].map(id_to_idx)
disc = disc.dropna(subset=['fam_idx']).copy()
disc['fam_idx'] = disc['fam_idx'].astype(int)
row_idx = disc['fam_idx'].values
y = disc['blue_eyes'].values.astype(np.float64)
print(f"Matched {len(row_idx)} discovery dogs in FAM. Blue={int(y.sum())}, Brown={int((1-y).sum())}")

# Read .bed in chunks of SNPs to compute fast Pearson correlation p-values (equivalent to Armitage trend test)
bed = open_bed(f'{base}/deane-coe_etal_canine_eye_color_GWAS_N3180_discovery_panel.bed')
n_snps = bim.shape[0]
chunk_size = 20000
pvals = np.ones(n_snps, dtype=np.float64)

y_centered = y - y.mean()
y_ss = np.sqrt(np.sum(y_centered ** 2))
n = len(y)

print("Running vectorized GWAS trend test across 213,245 SNPs...")
for start in range(0, n_snps, chunk_size):
    end = min(start + chunk_size, n_snps)
    G = bed.read(index=np.s_[row_idx, start:end], dtype=np.float32)
    # Impute missing genotypes with SNP mean
    col_means = np.nanmean(G, axis=0)
    nan_mask = np.isnan(G)
    if nan_mask.any():
        G[nan_mask] = np.take(col_means, np.where(nan_mask)[1])
    G_centered = G - G.mean(axis=0)
    g_ss = np.sqrt(np.sum(G_centered ** 2, axis=0))
    # Avoid division by zero for monomorphic SNPs
    valid = g_ss > 1e-8
    r = np.zeros(end - start, dtype=np.float64)
    r[valid] = np.dot(y_centered, G_centered[:, valid]) / (y_ss * g_ss[valid])
    r = np.clip(r, -0.999999, 0.999999)
    t_stat = r * np.sqrt((n - 2) / (1.0 - r ** 2))
    pvals[start:end] = 2.0 * stats.t.sf(np.abs(t_stat), df=n - 2)

bim['pval'] = pvals
sig = bim[bim['pval'] < 5e-8].sort_values('pval')
print(f"\nGWAS finished in {time.time() - t0:.2f}s")
print(f"SNPs passing GWAS p < 5e-8: {len(sig)}")
print("Chromosomes in significant SNPs:", sig['chrom'].value_counts().to_dict())
print("\nTop 15 SNPs:")
print(sig[['chrom', 'snp', 'pos', 'pval']].head(15).to_string(index=False))

# Save filtered 52-or-top SNPs dataset for fast experiments
top_snps_idx = sig.index.values if len(sig) > 0 else np.argsort(pvals)[:52]
G_sig = bed.read(index=np.s_[row_idx, top_snps_idx], dtype=np.float32)
col_means = np.nanmean(G_sig, axis=0)
nan_mask = np.isnan(G_sig)
if nan_mask.any():
    G_sig[nan_mask] = np.take(col_means, np.where(nan_mask)[1])

snp_cols = bim.loc[top_snps_idx, 'snp'].tolist()
df_out = pd.DataFrame(G_sig, columns=snp_cols)
df_out.insert(0, 'anonymous_id', disc['anonymous_id'].values)
df_out['blue_eyes'] = y.astype(int)
df_out['haplotype_count'] = disc['haplotype_count'].values
df_out['breed'] = disc['breed'].values
out_csv = r'c:\Users\Admin\FDP-EVC\data_dog\canine_eye_gwas_filtered.csv'
df_out.to_csv(out_csv, index=False)
sig.to_csv(r'c:\Users\Admin\FDP-EVC\data_dog\canine_eye_gwas_hits.csv', index=False)
print(f"\nSaved filtered dataset: {out_csv} with shape {df_out.shape}")

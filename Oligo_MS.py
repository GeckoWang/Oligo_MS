import scanpy as sc
import pandas as pd
import numpy as np
import seaborn as sns
import torch
import scvi
import os
import scipy
from anndata import read_h5ad
from scipy.stats import median_abs_deviation
from scipy.sparse import issparse
from scipy.sparse import csr_matrix
from tqdm import tqdm as progress_bar
import anndata as ad
from scvi.model import SCVI, SCANVI
from xarray.core.dataset_utils import as_dataset
import json
import warnings

import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects import numpy2ri
import anndata2ri

RHOME = "/data/slurm/wangjq/anaconda3/envs/sc/lib/R"
RLIB = os.path.join(RHOME, 'library')

r = ro.r
r(f'Sys.setenv(R_HOME = \"{RHOME}\")')
r(f'.libPaths(\"{RLIB}\")')

sc.settings.verbosity = 0


def filtering_reads(
        adata,
        filter_mt=False,
        outlier_threshold=5,
        mt_outlier_threshold=(3, 8),
        verbose=True,
        skip_ratio_check=False
):
    def is_outlier(adata, metric: str, nmads: int):
        M = adata.obs[metric]
        outlier = (M < np.median(M) - nmads * median_abs_deviation(M)) | (
                np.median(M) + nmads * median_abs_deviation(M) < M
        )
        return outlier

    adata.var_names_make_unique()
    adata.obs_names_make_unique()

    sc.pp.filter_cells(adata, min_genes=1, inplace=True)
    sc.pp.filter_genes(adata, min_cells=1, inplace=True)
    adata = adata.copy()

    raw_varinfo = adata.var_keys()
    raw_obsinfo = adata.obs_keys()

    if filter_mt:
        adata.var["mt"] = adata.var_names.str.startswith("MT-")
        # ribosomal genes
        adata.var["ribo"] = adata.var_names.str.startswith(("RPS", "RPL"))
        # hemoglobin genes.
        adata.var["hb"] = adata.var_names.str.contains(("^HB[^(P)]"))

        sc.pp.calculate_qc_metrics(
            adata, qc_vars=["mt", "ribo", "hb"], inplace=True, percent_top=[20], log1p=True
        )
    else:
        sc.pp.calculate_qc_metrics(
            adata, inplace=True, percent_top=[20], log1p=True
        )

    adata.obs["outlier"] = (
            is_outlier(adata, "log1p_total_counts", outlier_threshold)
            | is_outlier(adata, "log1p_n_genes_by_counts", outlier_threshold)
            | is_outlier(adata, "pct_counts_in_top_20_genes", outlier_threshold)
    )

    if filter_mt:
        adata.obs["mt_outlier"] = is_outlier(adata, "pct_counts_mt", mt_outlier_threshold[0]) | (
                adata.obs["pct_counts_mt"] > mt_outlier_threshold[1]
        )
        adata.obs['outlier'] = adata.obs['outlier'] | adata.obs['mt_outlier']

    raw_nobs = adata.n_obs
    adata = adata[(~adata.obs.outlier)].copy()

    if verbose:
        print(f"Total number of cells: {raw_nobs}")
        print(f"Number of cells after filtering of low quality cells: {adata.n_obs}")
        print(f"QC passing Ratio: {adata.n_obs / raw_nobs:.3f}")

    if not skip_ratio_check and (raw_nobs - adata.n_obs) > 0.2 * raw_nobs:
        raise ValueError(
            f"More than 20% of cells were filtered out ({raw_nobs - adata.n_obs} cells). "
            "Please check the filtering parameters and considerate performing qc in individual sample."
        )
    elif (raw_nobs - adata.n_obs) > 0.2 * raw_nobs:
        print(f"Warning: More than 20% of cells were filtered out ({raw_nobs - adata.n_obs} cells), but continuing as requested.")

    qc_varkeys = list(set(adata.var_keys()) - set(raw_varinfo))
    qc_obskeys = list(set(adata.obs_keys()) - set(raw_obsinfo))

    adata.uns['qc'] = {
        'obs': adata.obs[qc_obskeys],
        'var': adata.var[qc_varkeys]
    }

    adata.obs = adata.obs[raw_obsinfo]
    adata.var = adata.var[raw_varinfo]

    return adata


def filtering_reads_by_group(
        adata,
        group_by,
        **kwargs
):
    if isinstance(group_by, str):
        group_by = [group_by]
    if not all(g in adata.obs_keys() for g in group_by):
        raise ValueError(f"Group by keys {group_by} not found in adata.obs_keys().")
    adata_list = []
    verbose = kwargs.pop('verbose', None)
    all_groups = adata.obs[group_by].drop_duplicates().values
    for group in progress_bar(all_groups, desc="Filtering reads by group", disable=not verbose):
        group_mask = (adata.obs[group_by] == group).all(axis=1)
        adata_group = adata[group_mask].copy()
        adata_group = filtering_reads(adata_group, verbose=False, **kwargs)
        adata_list.append(adata_group)

    if verbose:
        print(f"Concating Total number of groups: {len(adata_list)}")

    adata_qc = sc.concat(adata_list)

    adata_qc.var_names_make_unique()
    adata_qc.obs_names_make_unique()
    adata_qc.uns['qc'] = adata.uns.get('qc', {})
    adata_qc.uns['qc']['group_by'] = group_by
    adata_qc.uns['qc']['group_by_values'] = all_groups.tolist()
    adata_qc.uns['qc']['filtering_reads_parameters'] = {
        'filter_mt': kwargs.get('filter_mt', False),
        'outlier_threshold': kwargs.get('outlier_threshold', 5),
    }
    if kwargs.get('filter_mt', False):
        adata_qc.uns['qc']['filtering_reads_parameters']['mt_outlier_threshold'] = str(
            kwargs.get('mt_outlier_threshold', (3, 8)))

    return adata_qc


def detect_doublets(adata, group_by=None):
    """Detect doublets in the dataset using the `scDblFinder` package.
    This function requires the `scDblFinder` R package to be installed and available in the R
    environment.
    Parameters
    ----------
    adata : AnnData
        The annotated data matrix.
    Returns
    -------
    adata : AnnData
        The annotated data matrix with additional fields in `obs`:
        - `doublet_score`: The score indicating the likelihood of being a doublet.
        - `doublet_class`: The classification of the cell as a doublet or not.
    """

    with ro.conversion.localconverter(
            ro.default_converter + pandas2ri.converter + numpy2ri.converter + anndata2ri.converter
    ):
        r("""
            library(scDblFinder)
            run_scdblfinder <- function(data_mat){
                sink("/dev/null")
                sce = scDblFinder(
                    SingleCellExperiment(
                        list(counts=data_mat),
                    )
                )
                sink()
                list(
                    doublet_score = sce$scDblFinder.score,
                    doublet_class = as.vector(sce$scDblFinder.class)
                    )
            }
            """
          )

        if group_by is not None:
            if isinstance(group_by, str):
                group_by = [group_by]
            if not all(g in adata.obs_keys() for g in group_by):
                raise ValueError(f"Group by keys {group_by} not found in adata.obs_keys().")
            adata.obs['doublet_score'] = np.nan
            adata.obs['doublet_class'] = np.nan

            all_groups = adata.obs[group_by].drop_duplicates().values
            for group in progress_bar(all_groups, desc="Detecting doublets by group"):
                group_mask = (adata.obs[group_by] == group).all(axis=1)
                adata_group = adata[group_mask].copy()
                scdb_res = r['run_scdblfinder'](adata_group.X.T)  # type: ignore
                adata.obs.loc[group_mask, 'doublet_score'] = scdb_res[0]
                adata.obs.loc[group_mask, 'doublet_class'] = scdb_res[1]
            adata.obs['doublet_class'] = pd.Categorical(adata.obs['doublet_class'])
        else:
            scdb_res = r['run_scdblfinder'](adata.X.T)  # type: ignore
            adata.obs['doublet_score'] = scdb_res[0]
            adata.obs['doublet_class'] = pd.Categorical(scdb_res[1])


def check_data_valid(
        adata
):
    obs_necessary_keys = [
        'brain_tissue_L1', 'brain_tissue_L2', 'brain_tissue_L3', 'donor',
        'disease', 'disease_category', 'cell_type_original', 'age', 'sex',
        'dataset_abbv',
    ]

    assert all(key in adata.obs_keys() for key in obs_necessary_keys), \
        f"adata.obs should contain the following keys: {obs_necessary_keys}"

    assert issparse(adata.X), "adata.X should be a sparse matrix."
    assert adata.raw is None, "adata.raw should be None."

    if sum(adata.var_names.str.startswith('ENSG')) > adata.n_vars // 10:
        raise ValueError(
            "adata.var_names should not contain too many ENSEMBL gene IDs. "
            "Please check the var_names and ensure they are gene symbols."
        )

    def is_count_data(array):
        if issparse(array):
            array = array.data
        int_converted = array.astype(int).astype(float)
        return np.all(array == int_converted)

    assert is_count_data(adata.X), "adata.X should contain count data."
    assert adata.X.min() >= 0, "adata.X should not contain negative values."

    if adata.layers:
        for layer in adata.layers.keys():
            assert layer in ['counts', 'normalized', 'scaled'], \
                f"adata.layers should only contain 'counts', 'normalized', or 'scaled' layers, but found {layer}."

    ### WARN part

    with open('valid_annotation.json', 'r') as f:
        valid_annotation = json.load(f)

    organ_keys = valid_annotation['Organ']
    for key, value in organ_keys.items():
        valids = value['values']
        if not all(adata.obs[key].isin(valids)):
            not_included = set(adata.obs[key].unique()) - set(valids)
            warnings.warn(
                f"adata.obs['{key}'] contains values not in the valid set: {not_included}. "
                "Please check the annotation.",
                UserWarning
            )

    Disease_keys = valid_annotation['Disease']
    categories = list(Disease_keys.keys())
    diseases = [x for k in Disease_keys.values() for x in k['values']]
    if not all(adata.obs['disease_category'].isin(categories)):
        not_included = set(adata.obs['disease_category'].unique()) - set(categories)
        warnings.warn(
            f"adata.obs['disease_category'] contains values not in the valid set: {not_included}. "
            "Please check the annotation.",
            UserWarning
        )
    if not all(adata.obs['disease'].isin(diseases)):
        not_included = set(adata.obs['disease'].unique()) - set(diseases)
        warnings.warn(
            f"adata.obs['disease'] contains values not in the valid set: {not_included}. "
            "Please check the annotation.",
            UserWarning
        )


def ensg2names(query_genes):
    gene_mapping = pd.read_parquet('./ref_gene_mapping.db')
    id2name = dict(zip(gene_mapping['gene_id'], gene_mapping['gene_name']))
    mapped = pd.Series(query_genes, name='gene_id').map(id2name)

    return pd.Series(mapped.values, index=query_genes, name='gene_name').dropna()


def transfer_adata_ensg2name(adata):
    query_genes = adata.var_names[adata.var_names.str.startswith('ENSG')]
    transfered = ensg2names(query_genes)
    transfered_dict = transfered.to_dict()
    var_map = {i: i for i in adata.var_names}
    var_map.update(transfered_dict)
    adata.var_names = adata.var_names.map(var_map)

    return adata



datasetname = "Oligo-MS_"

adata = ad.read_h5ad("./Oligo-MS.h5ad")

adata.var["ENSEMBL"] = adata.var_names
# transfer var_names into str
adata.var_names = adata.var["feature_name"].astype(str)
adata.var.rename(columns={"feature_name": "gene_name_original"}, inplace=True)
# ensg2name
adata = transfer_adata_ensg2name(adata)
adata.var_names_make_unique()
# quality control
adata_afterqc = filtering_reads(adata)
detect_doublets(adata_afterqc)

adata_afterqc.obs["disease"] = adata_afterqc.obs["disease"].replace({"normal": "Normal", "multiple sclerosis": "MS"})
adata_afterqc.obs["disease_category"] = "Others"
adata_afterqc.obs["sex"] = adata_afterqc.obs["sex"].replace({"female": 0, "male": 1})
adata_afterqc.obs["brain_tissue_L3"] = np.nan
adata_afterqc.obs["brain_tissue_L2"] = np.nan
adata_afterqc.obs["brain_tissue_L1"] = "White Matter"
adata_afterqc.obs.rename(columns={"cell_type": "cell_type_original"}, inplace=True)
adata_afterqc.obs.rename(columns={"donor_id": "donor"}, inplace=True)
adata_afterqc.obs["dataset_abbv"] = "Oligo-MS"
adata_afterqc.obs["age"] = adata_afterqc.obs["development_stage"].map({'60-year-old stage':60, '35-year-old stage': 35, '37-year-old stage': 37, '82-year-old stage':82, '64-year-old stage': 64, '57-year-old stage': 57, '49-year-old stage': 49, '44-year-old stage': 44})

# uns
adata_afterqc.uns["sample_info"] = {}
adata_afterqc.uns["sample_info"]["sample_ID"] = [
    f"{datasetname}{sid}" for sid in adata_afterqc.obs["donor"].astype(str)
]

payload = adata_afterqc.uns.pop("qc")
adata_afterqc.uns["qc"] = {f"{sample}": payload for sample in adata_afterqc.obs["donor"].astype(str)}

cleaned_out_path = "./Oligo-MS_cleaned.h5ad"
adata_afterqc.write_h5ad(cleaned_out_path)
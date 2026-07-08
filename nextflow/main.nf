#!/usr/bin/env nextflow

/*
Main pipeline for Regulatory Variant Effect Predictor.
This is a skeleton structure for learning purposes.
*/

nextflow.enable.dsl=2

// Define parameters in nextflow.config or via command line
params.input_data = "data/raw/mpra.csv"
params.outdir = "results"
params.subset = 1000

process PREPROCESS {
    tag "$input_file"
    publishDir [params.outdir, "processed"], mode 'copy'

    input:
    path input_file

    output:
    path "processed_data.csv", emit: processed_csv

    script:
    """
    # Call our python script for preprocessing
    python src/data/preprocess.py --input $input_file --subset ${params.subset} --output processed_data.csv
    """
}

process TRAIN_BASELINE {
    tag "Baseline"
    publishDir [params.outdir, "baseline"], mode 'copy'

    input:
    path processed_csv

    output:
    path "baseline_metrics.json", emit: metrics

    script:
    """
    python src/training/train_baseline.py --input $processed_csv --output baseline_metrics.json
    """
}

process TRAIN_DNABERT {
    tag "DNABERT-2"
    publishDir [params.outdir, "dnabert"], mode 'copy'

    // Use docker container for training
    container 'your-username/cre-mutation-train:latest'

    input:
    path processed_csv

    output:
    path "model_weights/", emit: model
    path "metrics.json", emit: metrics

    script:
    """
    python src/training/trainer.py --input $processed_csv --output_dir model_weights/
    """
}

workflow {
    // 1. Start with data
    input_ch = Channel.fromPath(params.input_data)

    // 2. Preprocess
    processed_data_ch = PREPROCESS(input_ch)

    // 3. Run baseline and DNABERT in parallel
    baseline_results = TRAIN_BASELINE(processed_data_ch.processed_csv)
    dnabert_results = TRAIN_DNABERT(processed_data_ch.processed_csv)
}

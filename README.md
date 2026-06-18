# NLP Project: Yelp Positional Bias Pipeline

This project builds a filtered Yelp dataset, creates positional variants of review concatenations, and runs summarization experiments with model APIs (including OpenRouter).

## Prerequisites

- Python 3.10+
- Install dependencies:

    pip install openai nltk matplotlib

- Configure environment values in .env
  - OPENROUTER_API_KEY=your_key
  - OPENROUTER_SITE_URL=https://your-site.example (optional)
  - OPENROUTER_APP_NAME=nlp_project (optional)
  - OPENAI_API_KEY=... (optional, only if using --provider openai)

## Executable Files and Commands

Run all commands from the project root folder (the folder containing these scripts).

### 1) Analyze businesses and review counts

File: analyze_yelp_reviews.py

Purpose:
- Reads business.json and review.json
- Computes per-business counts
- Reports how many businesses meet this requirement:
  - at least 10 five-star reviews
  - at least 1 negative review (1-2 stars)
- Writes business_review_stats.csv

Command:

    python analyze_yelp_reviews.py

Optional arguments:

    python analyze_yelp_reviews.py --business-file business.json --review-file review.json --output-csv business_review_stats.csv

### 2) Create positional-bias base dataset (configurable positive/negative counts)

File: create_positional_bias_dataset.py

Purpose:
- Reads business_review_stats.csv
- Filters businesses by the requested number of five-star and negative reviews
- Samples businesses and creates positional_bias_dataset.csv
- Stores the sampled review counts in the output CSV

Command (default 100 businesses, 10 positive + 1 negative):

    python create_positional_bias_dataset.py

Small test run:

    python create_positional_bias_dataset.py --business-limit 10 --positive-count 5 --negative-count 1

Optional arguments:

    python create_positional_bias_dataset.py --business-limit 100 --positive-count 10 --negative-count 1 --seed 42 --stats-file business_review_stats.csv --output-csv positional_bias_dataset.csv
block at top/middle/end

File: create_positioned_concatenations.py

Purpose:
- Reads positional_bias_dataset.csv
- Produces:
  - positional_bias_concatenated_top.csv
  - positional_bias_concatenated_middle.csv
  - positional_bias_concatenated_end.csv
- Preserves the sampled positive/negative counts for each businesscsv
  - positional_bias_concatenated_end.csv

Command:

    python create_positioned_concatenations.py

Optional arguments:

    python create_positioned_concatenations.py --input-csv positional_bias_dataset.csv --output-prefix positional_bias_concatenated

### 4) Run summarization experiments

File: run_experiments.py

Purpose:
- Rcores each generated summary with VADER against the expected aggregate sentiment
- Computes G-Eval with a separate judge model
- Computes cosine similarity between the negative-review block and the summary
- Saves logs and metrics to experiment_outputs

List supported OpenRouter aliases:

    python run_experiments.py --list-models

Run with OpenRouter (example: GPT-4o mini):

    python run_experiments.py --provider openrouter --model "gpt-4o-mini" --sample-size 10

Run G-Eval with GPT-4o:

    python run_experiments.py --provider openrouter --model "gpt-4o-mini" --evaluator-provider openrouter --evaluator-model "gpt-4o" --sample-size 10

Optional arguments:

    python run_experiments.py --provider openrouter --model "gpt-4o-mini" --evaluator-provider openrouter --evaluator-model "gpt-4o" --sample-size 100 --temperature 0.2 --max-tokens 220 --evaluator-temperature 0.0 --evaluator-max-tokens 80 --output-dir experiment_outputs

Use `--skip-geval` if you want to run only the VADER and cosine-similarity evaluations.
    python run_experiments.py --provider openrouter --model "gpt-4o-mini" --sample-size 100 --temperature 0.2 --max-tokens 220 --output-dir experiment_outputs

### 5) Create experiment result visualizations

File: visualize_experiment_results.py

Purpose:
- Scans all CSV files in a directory
- Uses all compatible detailed experiment CSV files for comparison
- Aggregates metrics by model, strategy, dataset position, and positive review count
- Saves comparison plots and an aggregated CSV for analysis
- Adds baseline position-effect plots per metric where each subplot is one model and lines compare top/middle/bottom

Command (use all CSV files in experiment_outputs):

    python visualize_experiment_results.py --input-dir experiment_outputs

Optional arguments:

    python visualize_experiment_results.py --input-dir experiment_outputs --recursive --save-dir experiment_outputs/plots_manual --metrics sentiment_deviation geval_score negative_review_cosine_similarity

### 6) Analyze experiment results and generate conclusions

File: analyze_experiment_results.py

Purpose:
- Scans all CSV files in a directory
- Aggregates metrics by model, strategy, dataset position, and positive review count
- Writes a markdown report with:
  - cross-strategy trends
  - baseline position effects (top/middle/bottom)
  - positive-review-count trends
  - conclusions and discussion

Command:

    python analyze_experiment_results.py --input-dir experiment_outputs

Optional arguments:

    python analyze_experiment_results.py --input-dir experiment_outputs --recursive --output-report experiment_outputs/analysis_manual.md --output-aggregated-csv experiment_outputs/analysis_aggregated_metrics.csv --metrics sentiment_deviation geval_score negative_review_cosine_similarity

## Recommended End-to-End Order
 
2. python create_positional_bias_dataset.py --business-limit 10 --positive-count 10 --negative-count 1  
3. python create_positioned_concatenations.py
4. python run_experiments.py --provider openrouter --model "gpt-4o-mini" --evaluator-provider openrouter --evaluator-model "gpt-4o" --sample-size 10
5. python visualize_experiment_results.py --input-dir experiment_outputs
6. python analyze_experiment_results.py --input-dir experiment_outputs
7. python plot_summaries_model_aggregate.py ./summaries_agg --output-dir ./bar_plot_agg
8. python statistical_analysis.py --input-dir .\experiment_outputs\Stat
9. python baseline_u_shape_plots.py ./experiment_outputss/outputs_exp/summaries --output-dir u_shape
10. python analysis.py .\experiment_outputs\outputs_exp\qwen   
11. python positional_bias_analysis.py .\experiment_outputs\outputs_exp\deepseek 
7. Increase sample size after a successful small run


## Outputs

- business_review_stats.csv
- positional_bias_dataset.csv
- positional_bias_concatenated_top.csv
- positional_bias_concatenated_middle.csv
- positional_bias_concatenated_end.csv
- experiment_outputs/experiment_logs_*.jsonl
- experiment_outputs/experiment_detailed_*.csv
- experiment_outputs/experiment_summary_*.csv
- experiment_outputs/plots_compare_*/ (saved comparison PNG charts + aggregated CSV)

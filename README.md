# Transcript Intelligence Take-Home Assignment

## Overview
This project analyzes enterprise call transcripts and turns raw conversation data into structured business insights for product, engineering, support, sales, and customer success leaders.

The solution includes:
- Transcript loading and preprocessing
- Topic/theme categorization
- Sentiment analysis across call types
- Churn/risk signal detection
- Stakeholder-specific business insights
- Exported CSV files and charts for presentation/demo

## Project Structure
```text
ASSESSMENT/
├── Dataset/                         # Provided transcript dataset
├── notebook.ipynb                   # Exploratory analysis and walkthrough notebook
├── src/
│   └── transcript_intelligence_pipeline.py
├── outputs/                         # Generated CSV outputs and summaries
├── charts/                          # Generated charts/visualizations
├── README.md
└── requirements.txt
```

## Main Deliverables
1. **Slide Deck** — presentation for product and engineering leadership.
2. **Notebook / Code Repository** — reference material showing the technical approach.
3. **Video Demo** — 5–10 minute walkthrough of the notebook, pipeline, outputs, and insights.

## Technical Approach
The solution uses a hybrid NLP approach:

1. Load transcript JSON files from each meeting folder.
2. Extract meeting title, summary, speaker transcript, metadata, sentiment fields, and action items.
3. Clean and structure transcript text.
4. Categorize transcripts into themes using TF-IDF vectorization and KMeans clustering.
5. Map clusters to business-readable themes.
6. Analyze sentiment trends by call type and theme.
7. Identify high-risk calls based on low sentiment and escalation signals.
8. Export charts and CSV summaries for the slide deck and demo.

## Key Insights Generated
- Most common transcript themes and examples
- Sentiment distribution across call types
- Highest-risk calls requiring follow-up
- Theme-level risk hotspots
- Stakeholder-specific insights for Support, Product, Engineering, Sales, and Customer Success

## How to Set Up
Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run the Pipeline
From the project root folder, run:

```bash
python src/transcript_intelligence_pipeline.py --dataset_path Dataset --output_dir outputs --chart_dir charts
```

Expected result:
- Processed transcript CSV files in `outputs/`
- Summary tables in `outputs/`
- Charts in `charts/`

## Important Output Files
```text
outputs/processed_transcripts.csv
outputs/topic_theme_examples.csv
outputs/sentiment_by_call_type.csv
outputs/theme_summary.csv
outputs/highest_risk_calls.csv
charts/call_type_volume.png
charts/sentiment_by_call_type.png
charts/theme_counts.png
charts/theme_sentiment.png
charts/duration_vs_sentiment.png
```

## Notes
This is not intended to be a production deployment. The goal is to demonstrate practical AI/NLP thinking, business insight generation, clean analysis, and a scalable direction for a Transcript Intelligence product.
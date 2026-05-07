"""
Transcript Intelligence take-home pipeline.

Usage:
  python src/transcript_intelligence_pipeline.py --dataset_path /path/to/dataset --output_dir outputs

This script loads the transcript dataset, creates call-type labels, clusters transcripts into
business themes, summarizes sentiment trends, and exports CSV + chart outputs for the deck/demo.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer


INTERNAL_DOMAIN = "@aegiscloud.com"

THEME_LABELS: Dict[int, str] = {
    0: "Audit & Compliance Prep",
    1: "Backup / Support Reliability Issues",
    2: "Detect Outage / Incident Response",
    3: "Sprint / Engineering Execution",
    4: "Renewal / Competitive Risk",
    5: "Comply v2 Launch & Adoption",
    6: "Identity & Access Management",
    7: "Billing / Commercial Operations",
}


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def infer_call_type(title: str, emails: List[str]) -> str:
    """Map calls into the assignment's three business buckets."""
    has_external = any(INTERNAL_DOMAIN not in (email or "") for email in emails)
    if not has_external:
        return "Internal"
    if re.match(r"^(Support Case|URGENT:|ESCALATION:)", title):
        return "Support"
    return "External / Account"


def load_transcripts(dataset_path: Path) -> pd.DataFrame:
    rows = []
    for meeting_dir in sorted(p for p in dataset_path.iterdir() if p.is_dir()):
        meeting_info = read_json(meeting_dir / "meeting-info.json")
        summary = read_json(meeting_dir / "summary.json")
        transcript = read_json(meeting_dir / "transcript.json")

        sentence_rows = transcript.get("data", [])
        transcript_text = " ".join(s.get("sentence", "") for s in sentence_rows)
        sentence_sentiments = [s.get("sentimentType") for s in sentence_rows]
        positive_sentence_pct = sum(x == "positive" for x in sentence_sentiments) / max(1, len(sentence_sentiments))
        negative_sentence_pct = sum(x == "negative" for x in sentence_sentiments) / max(1, len(sentence_sentiments))

        title = meeting_info.get("title", "")
        emails = meeting_info.get("allEmails", [])
        topics = summary.get("topics", [])
        action_items = summary.get("actionItems", [])

        rows.append(
            {
                "meeting_id": meeting_info.get("meetingId", meeting_dir.name),
                "title": title,
                "call_type": infer_call_type(title, emails),
                "start_time": meeting_info.get("startTime"),
                "duration_min": meeting_info.get("duration"),
                "participant_count": len(emails),
                "summary": summary.get("summary", ""),
                "topics": "; ".join(topics),
                "overall_sentiment": summary.get("overallSentiment"),
                "sentiment_score": float(summary.get("sentimentScore", 0)),
                "action_item_count": len(action_items),
                "action_items": " | ".join(action_items),
                "sentence_count": len(sentence_rows),
                "positive_sentence_pct": positive_sentence_pct,
                "negative_sentence_pct": negative_sentence_pct,
                "transcript_text": transcript_text,
            }
        )
    return pd.DataFrame(rows)


def categorize_themes(df: pd.DataFrame, n_clusters: int = 8) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster transcript title + summary + topic tags and apply human-readable labels."""
    clustering_text = (df["title"] + " " + df["summary"] + " " + df["topics"]).fillna("")
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.8)
    X = vectorizer.fit_transform(clustering_text)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=20, max_iter=200)
    labels = model.fit_predict(X)

    df = df.copy()
    df["theme_cluster"] = labels
    df["theme"] = df["theme_cluster"].map(THEME_LABELS)

    terms = vectorizer.get_feature_names_out()
    rows = []
    for cluster_id in sorted(set(labels)):
        top_idx = model.cluster_centers_[cluster_id].argsort()[-10:][::-1]
        examples = df[df["theme_cluster"] == cluster_id].sort_values("sentiment_score").head(3)["title"].tolist()
        rows.append(
            {
                "cluster_id": cluster_id,
                "theme": THEME_LABELS[cluster_id],
                "call_count": int((labels == cluster_id).sum()),
                "top_terms": ", ".join(terms[i] for i in top_idx),
                "example_transcripts": " | ".join(examples),
            }
        )
    return df, pd.DataFrame(rows)


def build_summary_tables(df: pd.DataFrame, output_dir: Path) -> Dict[str, pd.DataFrame]:
    by_call_type = (
        df.groupby("call_type")
        .agg(
            calls=("meeting_id", "count"),
            avg_sentiment=("sentiment_score", "mean"),
            low_sentiment_calls=("sentiment_score", lambda s: int((s < 3).sum())),
            pct_low_sentiment=("sentiment_score", lambda s: (s < 3).mean()),
            avg_duration_min=("duration_min", "mean"),
            avg_action_items=("action_item_count", "mean"),
        )
        .round(2)
        .reset_index()
    )

    by_theme = (
        df.groupby("theme")
        .agg(
            calls=("meeting_id", "count"),
            avg_sentiment=("sentiment_score", "mean"),
            low_sentiment_pct=("sentiment_score", lambda s: (s < 3).mean()),
            avg_duration_min=("duration_min", "mean"),
            avg_action_items=("action_item_count", "mean"),
        )
        .round(2)
        .sort_values("avg_sentiment")
        .reset_index()
    )

    risk_calls = df.sort_values("sentiment_score").head(15)[
        ["title", "call_type", "theme", "sentiment_score", "overall_sentiment", "duration_min", "action_item_count", "summary"]
    ]

    by_call_type.to_csv(output_dir / "sentiment_by_call_type.csv", index=False)
    by_theme.to_csv(output_dir / "theme_summary.csv", index=False)
    risk_calls.to_csv(output_dir / "highest_risk_calls.csv", index=False)
    return {"by_call_type": by_call_type, "by_theme": by_theme, "risk_calls": risk_calls}


def save_charts(df: pd.DataFrame, tables: Dict[str, pd.DataFrame], chart_dir: Path) -> None:
    chart_dir.mkdir(parents=True, exist_ok=True)

    # 1. Call type volume
    plt.figure(figsize=(7, 4.5))
    df["call_type"].value_counts().reindex(["Support", "External / Account", "Internal"]).plot(kind="bar")
    plt.title("Transcript Volume by Call Type")
    plt.ylabel("Number of calls")
    plt.xlabel("")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(chart_dir / "call_type_volume.png", dpi=180)
    plt.close()

    # 2. Sentiment by call type
    ordered = tables["by_call_type"].sort_values("avg_sentiment")
    plt.figure(figsize=(7, 4.5))
    plt.bar(ordered["call_type"], ordered["avg_sentiment"])
    plt.axhline(3.0, linestyle="--", linewidth=1)
    plt.title("Average Sentiment by Call Type")
    plt.ylabel("Average sentiment score (1-5)")
    plt.ylim(1, 5)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(chart_dir / "sentiment_by_call_type.png", dpi=180)
    plt.close()

    # 3. Theme count
    theme_counts = df["theme"].value_counts().sort_values()
    plt.figure(figsize=(8, 5))
    theme_counts.plot(kind="barh")
    plt.title("Discovered Transcript Themes")
    plt.xlabel("Number of calls")
    plt.tight_layout()
    plt.savefig(chart_dir / "theme_counts.png", dpi=180)
    plt.close()

    # 4. Theme risk: avg sentiment
    by_theme = tables["by_theme"].sort_values("avg_sentiment")
    plt.figure(figsize=(8, 5))
    plt.barh(by_theme["theme"], by_theme["avg_sentiment"])
    plt.axvline(3.0, linestyle="--", linewidth=1)
    plt.title("Risk Hotspots by Theme")
    plt.xlabel("Average sentiment score (1-5)")
    plt.xlim(1, 5)
    plt.tight_layout()
    plt.savefig(chart_dir / "theme_sentiment.png", dpi=180)
    plt.close()

    # 5. Duration vs sentiment
    plt.figure(figsize=(7, 5))
    for call_type, subset in df.groupby("call_type"):
        plt.scatter(subset["duration_min"], subset["sentiment_score"], label=call_type, alpha=0.75)
    plt.axhline(3.0, linestyle="--", linewidth=1)
    plt.title("Long Calls + Low Sentiment = Escalation Candidates")
    plt.xlabel("Call duration (minutes)")
    plt.ylabel("Sentiment score")
    plt.ylim(1, 5)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(chart_dir / "duration_vs_sentiment.png", dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--chart_dir", type=Path, default=Path("charts"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.chart_dir.mkdir(parents=True, exist_ok=True)

    df = load_transcripts(args.dataset_path)
    df, theme_examples = categorize_themes(df)
    df.to_csv(args.output_dir / "processed_transcripts.csv", index=False)
    theme_examples.to_csv(args.output_dir / "topic_theme_examples.csv", index=False)

    tables = build_summary_tables(df, args.output_dir)
    save_charts(df, tables, args.chart_dir)

    print(f"Processed {len(df)} transcripts")
    print("Call type counts:")
    print(df["call_type"].value_counts())
    print("\nAverage sentiment by call type:")
    print(tables["by_call_type"])
    print(f"\nOutputs written to {args.output_dir.resolve()} and {args.chart_dir.resolve()}")


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path

from app.rag.vector_store import load_vector_store
from app.rag.embeddings import create_embeddings
from app.rag.retriever import retrieve_relevant_chunks


GOLDEN_FILE = Path("evaluation/golden_questions.json")
RESULTS_FILE = Path("evaluation/results.json")
PERSIST_DIR = "data/processed"
TOP_K = 5


def baseline_search(query, top_k=5):
    """Retrieve chunks using vector search only."""
    index, chunks = load_vector_store(PERSIST_DIR)

    query_vector = create_embeddings([query])
    scores, positions = index.search(
        query_vector,
        min(top_k, index.ntotal)
    )

    results = []

    for position in positions[0]:
        if position != -1:
            results.append(chunks[position])

    return results


def check_retrieval(results, keywords):
    """Check whether expected keywords appear in retrieved chunks."""
    retrieved_text = " ".join(
        chunk["text"] for chunk in results
    ).lower()

    matched = [
        keyword for keyword in keywords
        if keyword.lower() in retrieved_text
    ]

    return len(matched) / len(keywords) if keywords else 0


def evaluate(limit=None):
    if not GOLDEN_FILE.exists():
        raise FileNotFoundError(
            f"Golden questions file not found: {GOLDEN_FILE}"
        )

    with open(GOLDEN_FILE, "r", encoding="utf-8") as file:
        golden_data = json.load(file)

    questions = golden_data["questions"][:limit] if limit else golden_data["questions"]

    if not questions:
        raise ValueError("No golden questions found.")

    baseline_scores = []
    improved_scores = []
    question_results = []

    print("\nStarting RAG evaluation...")
    print(f"Total questions: {len(questions)}\n")

    for item in questions:
        question = item["question"]
        keywords = item["keywords"]

        baseline_results = baseline_search(
            question,
            top_k=TOP_K
        )

        improved_results = retrieve_relevant_chunks(
            question,
            persist_dir=PERSIST_DIR,
            initial_top_k=20,
            final_top_k=TOP_K
        )

        baseline_score = check_retrieval(
            baseline_results,
            keywords
        )

        improved_score = check_retrieval(
            improved_results,
            keywords
        )

        baseline_scores.append(baseline_score)
        improved_scores.append(improved_score)

        question_results.append({
            "id": item["id"],
            "question": question,
            "baseline_score": round(baseline_score, 4),
            "improved_score": round(improved_score, 4),
            "baseline_pages": sorted({
                chunk["page"] for chunk in baseline_results
            }),
            "improved_pages": sorted({
                chunk["page"] for chunk in improved_results
            })
        })

        print(f"Question {item['id']}: {question}")
        print(f"  Baseline: {baseline_score:.2%}")
        print(f"  Improved: {improved_score:.2%}")

    baseline_average = sum(baseline_scores) / len(baseline_scores)
    improved_average = sum(improved_scores) / len(improved_scores)

    improvement = (improved_average - baseline_average) * 100

    report = {
        "total_questions": len(questions),
        "baseline_keyword_recall": round(baseline_average, 4),
        "improved_keyword_recall": round(improved_average, 4),
        "improvement_percentage_points": round(improvement, 2),
        "question_results": question_results
    }

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Questions evaluated: {len(questions)}")
    print(f"Baseline keyword recall: {baseline_average:.2%}")
    print(f"Improved keyword recall: {improved_average:.2%}")
    print(f"Improvement: {improvement:.2f} percentage points")
    print(f"\nResults saved to: {RESULTS_FILE}")
    print("========================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    evaluate(limit=args.limit)

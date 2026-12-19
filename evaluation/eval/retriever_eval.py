import json
import re
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
from core.vector_store import get_embeddings, get_retriever

load_dotenv()

GOLDEN_PATH = ROOT_DIR / "evaluation/goldens/rag_goldens.json"
VECTOR_DB_DIR = ROOT_DIR / "evaluation/vector_db"
RESULTS_PATH = ROOT_DIR / "evaluation/results/reranker_result.json"

COLLECTION_NAME = "rag_evaluation"

CANDIDATE_K = 10
TOP_K = 5
THRESHOLD = 0.7
WAIT_TIME = 15

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class GroqJudge(DeepEvalBaseLLM):

    def __init__(self):
        self.model = ChatGroq(
            model="qwen/qwen3.8-27b",
            temperature=0
        )

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        response = self.model.invoke(prompt).content
        return re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()

    async def a_generate(self, prompt: str) -> str:
        response = (await self.model.ainvoke(prompt)).content
        return re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()

    def get_model_name(self):
        return "qwen/qwen3.8-27b"


class RerankingRetriever:

    def __init__(self, vector_store, reranker):
        self.vector_store = vector_store
        self.reranker = reranker

    def invoke(self, query, video_id):

        # Retrieve candidate chunks using existing dense retriever
        retriever = get_retriever(
            self.vector_store,
            k=CANDIDATE_K,
            filter={"video_id": video_id}
        )

        documents = retriever.invoke(query)

        if not documents:
            return []

        # Prepare query-document pairs
        pairs = [
            (query, doc.page_content)
            for doc in documents
        ]

        # Calculate relevance scores
        scores = self.reranker.predict(pairs)

        # Rank documents by score
        ranked_docs = sorted(
            zip(documents, scores),
            key=lambda x: float(x[1]),
            reverse=True
        )

        # Return top-k documents
        return [
            doc for doc, score in ranked_docs[:TOP_K]
        ]


def run():

    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        goldens = json.load(f)

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(VECTOR_DB_DIR)
    )

    print(f"Golden questions: {len(goldens)}")
    print(f"Vector DB chunks: {vector_store._collection.count()}")

    print("\nLoading Cross-Encoder Reranker...")

    reranker = CrossEncoder(RERANKER_MODEL)

    retriever = RerankingRetriever(vector_store, reranker)

    judge = GroqJudge()

    recall_metric = ContextualRecallMetric(
        threshold=THRESHOLD,
        model=judge,
        include_reason=False,
        async_mode=False,
        verbose_mode=False
    )

    precision_metric = ContextualPrecisionMetric(
        threshold=THRESHOLD,
        model=judge,
        include_reason=False,
        async_mode=False,
        verbose_mode=False
    )

    results = []
    recall_scores = []
    precision_scores = []

    unanswerable_evaluated = 0
    unanswerable_correct = 0
    errors = 0

    for i, g in enumerate(goldens):

        print(f"\n[{i + 1}/{len(goldens)}] {g['question_id']}: {g['question']}")

        try:

            retrieved_docs = retriever.invoke(
                g["question"],
                g["video_id"]
            )

            retrieval_context = [
                doc.page_content for doc in retrieved_docs
            ]

            if not g["answerable"]:

                prompt = f"""Question:
{g['question']}

Retrieved Context:
{chr(10).join(retrieval_context)}

Does the retrieved context contain sufficient evidence to answer the question?
Use ONLY the retrieved context.
Respond with exactly YES or NO."""

                response = judge.generate(prompt).upper()

                if response.startswith("NO"):
                    unanswerable_correct += 1
                    print("Unanswerable: Correct")
                elif response.startswith("YES"):
                    print("Unanswerable: Incorrect")
                else:
                    raise ValueError(f"Invalid judge response: {response}")

                unanswerable_evaluated += 1

                results.append({
                    "question_id": g["question_id"],
                    "answerable": False,
                    "correct": response.startswith("NO")
                })

            else:

                test_case = LLMTestCase(
                    input=g["question"],
                    actual_output="Retriever evaluation only.",
                    expected_output="\n".join(g["ideal_context"]),
                    retrieval_context=retrieval_context
                )

                recall_metric.measure(test_case)
                precision_metric.measure(test_case)

                recall = recall_metric.score
                precision = precision_metric.score

                recall_scores.append(recall)
                precision_scores.append(precision)

                results.append({
                    "question_id": g["question_id"],
                    "answerable": True,
                    "contextual_recall": recall,
                    "contextual_precision": precision
                })

                print(f"Recall: {recall:.2f}")
                print(f"Precision: {precision:.2f}")

            RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

            with open(RESULTS_PATH, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=4)

            print(f"Completed: {g['question_id']}")

        except Exception as e:
            errors += 1
            print(f"Failed: {e}")

        if i < len(goldens) - 1:
            time.sleep(WAIT_TIME)

    print("\n" + "=" * 15)
    print("RERANKER EVALUATION RESULTS")
    print("=" * 15)

    if recall_scores:
        print(f"Average Contextual Recall: {sum(recall_scores) / len(recall_scores):.2f}")
        print(f"Average Contextual Precision: {sum(precision_scores) / len(precision_scores):.2f}")

    if unanswerable_evaluated:
        accuracy = unanswerable_correct / unanswerable_evaluated
        print(f"Unanswerable Detection Accuracy: {accuracy:.2f}")

    print(f"\nAnswerable evaluated: {len(recall_scores)}")
    print(f"Unanswerable evaluated: {unanswerable_evaluated}")
    print(f"Correctly detected: {unanswerable_correct}")
    print(f"Errors: {errors}")
    print(f"Results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    print("\nStarting Reranker Evaluation...\n")
    run()



# # EVAL RG001
# import json
# import re
# import sys
# import time
# from pathlib import Path

# ROOT_DIR = Path(__file__).resolve().parents[2]
# sys.path.insert(0, str(ROOT_DIR))

# from dotenv import load_dotenv
# from langchain_groq import ChatGroq
# from langchain_chroma import Chroma
# from sentence_transformers import CrossEncoder
# from deepeval.models import DeepEvalBaseLLM
# from deepeval.test_case import LLMTestCase
# from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
# from core.vector_store import get_embeddings, get_retriever

# load_dotenv()

# GOLDEN_PATH = ROOT_DIR / "evaluation/goldens/rag_goldens.json"
# VECTOR_DB_DIR = ROOT_DIR / "evaluation/vector_db"
# RESULTS_PATH = ROOT_DIR / "evaluation/results/reranker_rag001_debug.json"

# COLLECTION_NAME = "rag_evaluation"

# CANDIDATE_K = 10
# TOP_K = 4
# THRESHOLD = 0.7
# WAIT_TIME = 15

# RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# class GroqJudge(DeepEvalBaseLLM):

#     def __init__(self):
#         self.model = ChatGroq(
#             model="qwen/qwen3.8-27b",
#             temperature=0
#         )

#     def load_model(self):
#         return self.model

#     def generate(self, prompt: str) -> str:
#         response = self.model.invoke(prompt).content
#         return re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()

#     async def a_generate(self, prompt: str) -> str:
#         response = (await self.model.ainvoke(prompt)).content
#         return re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()

#     def get_model_name(self):
#         return "qwen/qwen3.8-27b"


# class RerankingRetriever:

#     def __init__(self, vector_store, reranker):
#         self.vector_store = vector_store
#         self.reranker = reranker

#     def invoke(self, query, video_id):

#         # Retrieve candidate chunks using existing dense retriever
#         retriever = get_retriever(
#             self.vector_store,
#             k=CANDIDATE_K,
#             filter={"video_id": video_id}
#         )

#         documents = retriever.invoke(query)

#         if not documents:
#             return []

#         # Prepare query-document pairs
#         pairs = [
#             (query, doc.page_content)
#             for doc in documents
#         ]

#         # Calculate relevance scores
#         scores = self.reranker.predict(pairs)

#         # Rank documents by score
#         ranked_docs = sorted(
#             zip(documents, scores),
#             key=lambda x: float(x[1]),
#             reverse=True
#         )

#         # Ranking debug prints
#         print("\n" + "=" * 60)
#         print("RERANKING DEBUG")
#         print("=" * 60)

#         print(f"\nQuery: {query}")
#         print(f"Video ID: {video_id}")
#         print(f"Candidate chunks retrieved: {len(documents)}")

#         for rank, (doc, score) in enumerate(ranked_docs, 1):
#             print(f"\nRank: {rank}")
#             print(f"Cross-Encoder Score: {float(score):.4f}")
#             print(f"Metadata: {doc.metadata}")
#             print(f"Content: {doc.page_content}")

#         print("\n" + "=" * 60)
#         print(f"Returning Top {TOP_K} Chunks")
#         print("=" * 60)

#         # Return top-k documents
#         return [
#             doc for doc, score in ranked_docs[:TOP_K]
#         ]


# def run():

#     with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
#         goldens = json.load(f)

#     vector_store = Chroma(
#         collection_name=COLLECTION_NAME,
#         embedding_function=get_embeddings(),
#         persist_directory=str(VECTOR_DB_DIR)
#     )

#     print(f"Golden questions: {len(goldens)}")
#     print(f"Vector DB chunks: {vector_store._collection.count()}")

#     print("\nLoading Cross-Encoder Reranker...")

#     reranker = CrossEncoder(RERANKER_MODEL)

#     retriever = RerankingRetriever(vector_store, reranker)

#     judge = GroqJudge()

#     recall_metric = ContextualRecallMetric(
#         threshold=THRESHOLD,
#         model=judge,
#         include_reason=False,
#         async_mode=False,
#         verbose_mode=False
#     )

#     precision_metric = ContextualPrecisionMetric(
#         threshold=THRESHOLD,
#         model=judge,
#         include_reason=False,
#         async_mode=False,
#         verbose_mode=False
#     )

#     results = []
#     recall_scores = []
#     precision_scores = []

#     unanswerable_evaluated = 0
#     unanswerable_correct = 0
#     errors = 0

#     for i, g in enumerate(goldens):

#         if g["question_id"] != "RAG_001":
#             continue

#         print(f"\n[{i + 1}/{len(goldens)}] {g['question_id']}: {g['question']}")

#         try:

#             retrieved_docs = retriever.invoke(
#                 g["question"],
#                 g["video_id"]
#             )

#             retrieval_context = [
#                 doc.page_content for doc in retrieved_docs
#             ]

#             if not g["answerable"]:

#                 prompt = f"""Question:
# {g['question']}

# Retrieved Context:
# {chr(10).join(retrieval_context)}

# Does the retrieved context contain sufficient evidence to answer the question?
# Use ONLY the retrieved context.
# Respond with exactly YES or NO."""

#                 response = judge.generate(prompt).upper()

#                 if response.startswith("NO"):
#                     unanswerable_correct += 1
#                     print("Unanswerable: Correct")
#                 elif response.startswith("YES"):
#                     print("Unanswerable: Incorrect")
#                 else:
#                     raise ValueError(f"Invalid judge response: {response}")

#                 unanswerable_evaluated += 1

#                 results.append({
#                     "question_id": g["question_id"],
#                     "answerable": False,
#                     "correct": response.startswith("NO")
#                 })

#             else:

#                 test_case = LLMTestCase(
#                     input=g["question"],
#                     actual_output="Retriever evaluation only.",
#                     expected_output="\n".join(g["ideal_context"]),
#                     retrieval_context=retrieval_context
#                 )

#                 recall_metric.measure(test_case)
#                 precision_metric.measure(test_case)

#                 recall = recall_metric.score
#                 precision = precision_metric.score

#                 recall_scores.append(recall)
#                 precision_scores.append(precision)

#                 results.append({
#                     "question_id": g["question_id"],
#                     "answerable": True,
#                     "contextual_recall": recall,
#                     "contextual_precision": precision
#                 })

#                 print(f"Recall: {recall:.2f}")
#                 print(f"Precision: {precision:.2f}")

#             RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

#             with open(RESULTS_PATH, "w", encoding="utf-8") as f:
#                 json.dump(results, f, indent=4)

#             print(f"Completed: {g['question_id']}")

#         except Exception as e:
#             errors += 1
#             print(f"Failed: {e}")

#         if i < len(goldens) - 1:
#             time.sleep(WAIT_TIME)

#     print("\n" + "=" * 15)
#     print("RERANKER EVALUATION RESULTS")
#     print("=" * 15)

#     if recall_scores:
#         print(f"Average Contextual Recall: {sum(recall_scores) / len(recall_scores):.2f}")
#         print(f"Average Contextual Precision: {sum(precision_scores) / len(precision_scores):.2f}")

#     if unanswerable_evaluated:
#         accuracy = unanswerable_correct / unanswerable_evaluated
#         print(f"Unanswerable Detection Accuracy: {accuracy:.2f}")

#     print(f"\nAnswerable evaluated: {len(recall_scores)}")
#     print(f"Unanswerable evaluated: {unanswerable_evaluated}")
#     print(f"Correctly detected: {unanswerable_correct}")
#     print(f"Errors: {errors}")
#     print(f"Results saved to: {RESULTS_PATH}")


# if __name__ == "__main__":
#     print("\nStarting Reranker Evaluation...\n")
#     run()
from sentence_transformers import CrossEncoder


class RerankingRetriever:

    def __init__(
        self,
        vectorstore,
        candidate_k=10,
        top_k=5,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        self.vectorstore = vectorstore
        self.candidate_k = candidate_k
        self.top_k = top_k

        self.reranker = CrossEncoder(model_name)

    def invoke(self, query, video_id):

        # Step 1: Retrieve candidate chunks
        documents = self.vectorstore.similarity_search(
            query,
            k=self.candidate_k,
            filter={"video_id": video_id}
        )

        if not documents:
            return []

        # Step 2: Prepare query-document pairs
        pairs = [
            (query, doc.page_content)
            for doc in documents
        ]

        # Step 3: Calculate relevance scores
        scores = self.reranker.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False
        )

        # Step 4: Rank documents
        ranked_documents = sorted(
            zip(documents, scores),
            key=lambda x: float(x[1]),
            reverse=True
        )

        # Step 5: Display ranking
        for rank, (document, score) in enumerate(ranked_documents, 1):
            print(f"Rank {rank} | Score: {float(score):.4f}")

        # Step 6: Return top-k documents
        return [
            document
            for document, score in ranked_documents[:self.top_k]
        ]
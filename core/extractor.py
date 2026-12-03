import os
import json
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter


def get_llm():
    return ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2
    )


def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200
    )

    return splitter.split_text(transcript)


def extract_insights(transcript: str) -> dict:

    empty_result = {
        "action_items": [],
        "key_decisions": [],
        "open_questions": []
    }

    if not transcript or not transcript.strip():
        return empty_result

    llm = get_llm()

    map_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert meeting analyst.

            Extract the following from the meeting transcript:

            1. Action items: Task, owner (if mentioned), deadline (if mentioned).
            2. Key decisions: Important decisions made.
            3. Open questions: Unresolved questions and follow-ups.

            Rules:
            - Extract only explicitly stated information.
            - Never invent owners, deadlines, or details.
            - Preserve names, dates, and important details.
            - Return valid JSON only, using this exact structure:

            {{
                "action_items": ["Task description, Owner: ..., Deadline: ..."],
                "key_decisions": ["Decision description"],
                "open_questions": ["Question or follow-up"]
            }}

            If a category has no information, return an empty array.
            """
        ),
        ("human", "{text}")
    ])

    map_chain = map_prompt | llm

    chunks = split_transcript(transcript)
    partial_results = []

    for index, chunk in enumerate(chunks, start=1):

        print(f"Extracting insights from chunk {index}/{len(chunks)}...")

        result = map_chain.invoke({"text": chunk})
        partial_results.append(result.content)

    combined_results = "\n\n".join(partial_results)

    reduce_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert meeting analyst.

            Consolidate the partial meeting insights into one final result.

            Rules:
            - Remove duplicate action items and decisions.
            - Merge repeated mentions of the same task.
            - Preserve all unique information.
            - Do not invent missing details.
            - Return valid JSON only, with exactly these three keys:

            {{
                "action_items": [],
                "key_decisions": [],
                "open_questions": []
            }}

            Every value must be an array of strings.
            Do not include markdown code fences or explanations.
            """
        ),
        ("human", "{text}")
    ])

    reduce_chain = reduce_prompt | llm

    print("Consolidating extracted insights...")

    final_result = reduce_chain.invoke({
        "text": combined_results
    })

    try:
        insights = json.loads(final_result.content)

        return {
            "action_items": insights.get("action_items", []),
            "key_decisions": insights.get("key_decisions", []),
            "open_questions": insights.get("open_questions", [])
        }

    except (json.JSONDecodeError, AttributeError, TypeError) as e:
        print(f"Could not parse meeting insights JSON: {e}")
        return empty_result
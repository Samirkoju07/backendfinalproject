import os
import random
import re
import traceback
from dotenv import load_dotenv
from fastapi import APIRouter, Body, Depends, HTTPException, status, Request
from typing import List, Optional, Dict, Any
from qdrant_client import QdrantClient, models
import google.generativeai as genai

# Assuming load_dotenv() is handled early in your application startup (e.g., in main.py)

GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "mock_test_content")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "models/text-embedding-004")
CHAPTER_IDENTIFIER_KEY = os.getenv("QDRANT_CHAPTER_KEY", "chapter_identifier")
DEFAULT_GENERATION_TEMPERATURE = float(os.getenv("DEFAULT_GENERATION_TEMPERATURE", "0.2"))
AI_NOVEL_GENERATION_TEMPERATURE = float(os.getenv("AI_NOVEL_GENERATION_TEMPERATURE", "0.7"))

generation_model = None
try:
    genai.configure(api_key=GOOGLE_API_KEY)
    generation_model = genai.GenerativeModel('gemini-2.0-flash')
    print("Gemini models configured successfully in generator.")
except Exception as e:
    print(f"FATAL: Failed to configure Gemini model in generator: {e}")

qdrant_client = None
try:
    qdrant_client = QdrantClient(url=QDRANT_URL, timeout=60)
    print("Qdrant client configured and collection potentially available in generator.")
except Exception as e:
    print(f"ERROR configuring Qdrant client in generator: {e}")
    qdrant_client = None

def clean_pdf_text(text: str) -> str:
    return text.strip()

async def get_query_embedding(text: str) -> Optional[List[float]]:
    if not text:
        return None
    if not generation_model:
         print("ERROR: Gemini model not available for embedding.")
         return None
    try:
        result = genai.embed_content(model=EMBEDDING_MODEL_NAME, content=text, task_type="RETRIEVAL_QUERY")
        return result['embedding']
    except Exception as e:
        print(f"ERROR generating query embedding for '{text[:50]}...': {e}")
        return None

async def retrieve_relevant_chunks(
    field: str,
    subject: str,
    source_filename: Optional[str],
    source_type: str,
    query_text: str,
    limit: int = 7,
    chapter_identifier: Optional[str] = None
) -> str:
    if not qdrant_client:
        print("ERROR: Qdrant client not available for retrieval.")
        return ""
    if not source_filename:
        print("Warning: No source filename provided for retrieval.")
        return ""

    print(f"   Retrieving {limit} chunks for {source_type} '{source_filename}'"
          f"{f' chapter_id: {chapter_identifier}' if chapter_identifier else ''} based on query: '{query_text[:50]}...'")
    query_embedding = await get_query_embedding(query_text)
    if not query_embedding:
        print("   Failed to get query embedding.")
        return ""

    filter_conditions = [
        models.FieldCondition(key="field", match=models.MatchValue(value=field)),
        models.FieldCondition(key="source_filename", match=models.MatchValue(value=source_filename)),
        models.FieldCondition(key="source_type", match=models.MatchValue(value=source_type))
    ]

    if subject:
        filter_conditions.append(models.FieldCondition(key="subject", match=models.MatchValue(value=subject)))

    if chapter_identifier:
        filter_conditions.append(
            models.FieldCondition(key=CHAPTER_IDENTIFIER_KEY, match=models.MatchValue(value=chapter_identifier))
        )

    search_filter = models.Filter(must=filter_conditions)

    try:
        search_result = qdrant_client.search(
            collection_name=QDRANT_COLLECTION_NAME,
            query_vector=query_embedding,
            query_filter=search_filter,
            limit=limit,
        )
        retrieved_texts = [clean_pdf_text(hit.payload['text']) for hit in search_result if hit.payload and 'text' in hit.payload]
        retrieved_texts = [text for text in retrieved_texts if text]
        combined_text = "\n\n---\n\n".join(retrieved_texts)
        print(f"   Retrieved {len(retrieved_texts)} cleaned chunks for '{source_filename}'"
              f"{f' (chapter: {chapter_identifier})' if chapter_identifier else ''}. Combined length: {len(combined_text)} chars.")
        return combined_text
    except Exception as e:
        print(f"ERROR during Qdrant search for '{source_filename}'"
              f"{f' (chapter: {chapter_identifier})' if chapter_identifier else ''}: {e}")
        return ""

async def generate_questions_llm(prompt: str, num_expected: int, source_tag: str, temperature: float = DEFAULT_GENERATION_TEMPERATURE) -> List[str]:
    if not generation_model:
        print(f"Error: [LLM Call - {source_tag}] Generation model not available.")
        return []
    if num_expected <= 0:
        return []

    generated = []
    try:
        if generation_model is None:
            print(f"Error: [LLM Call - {source_tag}] Generation model is None (not configured).")
            return []

        generation_config = genai.types.GenerationConfig(
            temperature=temperature
        )
        print(f"   [LLM Call - {source_tag}] Sending prompt (first 300 chars): {prompt[:300].replace ('n', ' ')}... with temp: {temperature}")

        response = generation_model.generate_content(
            prompt,
            generation_config=generation_config
        )

        if response.parts:
            raw_text = response.parts[0].text.strip()
            potential_blocks = re.split(r'\nQuestion:', '\n'+raw_text)

            for block in potential_blocks:
                if not block.strip(): continue
                lines = ("Question:" + block).strip().split('\n')
                question_line = ""
                options = {"A": "", "B": "", "C": "", "D": ""}
                answer_line = ""
                current_option = None

                for line in lines:
                    line_strip = line.strip()
                    if not line_strip: continue
                    if line_strip.startswith("Question:"):
                        question_line = line_strip
                    elif line_strip.startswith("A)"):
                        options["A"] = line_strip
                        current_option = "A"
                    elif line_strip.startswith("B)"):
                        options["B"] = line_strip
                        current_option = "B"
                    elif line_strip.startswith("C)"):
                        options["C"] = line_strip
                        current_option = "C"
                    elif line_strip.startswith("D)"):
                        options["D"] = line_strip
                        current_option = "D"
                    elif line_strip.lower().startswith("answer:"):
                        answer_line = line_strip
                        current_option = None
                    elif current_option and options[current_option]:
                        options[current_option] += "\n" + line

                if question_line and all(options.values()) and answer_line:
                    formatted_lines = [question_line]
                    formatted_lines.extend([options[k] for k in sorted(options.keys())])
                    formatted_lines.append(answer_line)
                    generated.append("\n".join(formatted_lines))
        elif response.prompt_feedback and response.prompt_feedback.block_reason:
            print(f" [LLM Call - {source_tag}] Blocked: {response.prompt_feedback.block_reason}")
    except Exception as e:
        print(f" [LLM Call - {source_tag}] Error: {type(e).__name__}: {e}")

    print(f" [LLM Call - {source_tag}] Parsed {len(generated)} questions from response.")
    return generated

def extract_questions_from_text(text: str) -> List[str]:
    extracted_questions = []
    question_blocks = re.split(r'(?m)^Question:\s*', text)
    for block in question_blocks:
        if not block.strip():
            continue
        lines = block.strip().split('\n')
        if not lines:
            continue
        question_text = lines[0].strip()
        if not question_text:
            continue
        option_lines = []
        answer_line = None
        for line in lines[1:]:
            line_strip = line.strip()
            if re.match(r'^[A-D]\)\s', line_strip):
                option_lines.append(line_strip)
            elif line_strip.lower().startswith("answer:"):
                answer_line = line_strip
            elif option_lines and not re.match(r'^[A-D]\)\s', line_strip) and not line_strip.lower().startswith("answer:"):
                if option_lines:
                    option_lines[-1] += "\n" + line_strip
        if len(option_lines) == 4 and answer_line:
            options_dict = {}
            for option_line in option_lines:
                match = re.match(r'([A-D])\)\s*(.*)', option_line, re.DOTALL)
                if match:
                    options_dict[match.group(1)] = option_line.strip()

            if len(options_dict) == 4:
                full_question_str = f"Question: {question_text}\n" + \
                                     "\n".join([options_dict.get(key, "") for key in sorted(options_dict.keys())])
                full_question_str += f"\n{answer_line}"
                extracted_questions.append(full_question_str)
    print(f"Extracted {len(extracted_questions)} questions from text.")
    return extracted_questions

class RAGQuestionGenerator:
    MCQ_FORMAT_PROMPT_TEMPLATE = """
Each question must follow this format exactly:
Question: <question text>
A) <option text A>
B) <option text B>
C) <option text C>
D) <option text D>
Answer: <correct option letter, e.g., A or B or C or D>"""

    async def get_distinct_chapters_for_book(
        self, field: str, subject: str, book_filename: str
    ) -> List[str]:
        if not qdrant_client:
            print(f"Qdrant client not available in get_distinct_chapters_for_book for {book_filename}")
            return []
        try:
            all_hits = []
            next_offset = None
            while True:
                scroll_result, next_offset = qdrant_client.scroll(
                    collection_name=QDRANT_COLLECTION_NAME,
                    scroll_filter=models.Filter(must=[
                        models.FieldCondition(key="field", match=models.MatchValue(value=field)),
                        models.FieldCondition(key="subject", match=models.MatchValue(value=subject)),
                        models.FieldCondition(key="source_filename", match=models.MatchValue(value=book_filename)),
                        models.FieldCondition(key="source_type", match=models.MatchValue(value="book"))
                    ]),
                    limit=250,
                    offset=next_offset,
                    with_payload=[CHAPTER_IDENTIFIER_KEY],
                    with_vectors=False
                )
                all_hits.extend(scroll_result)
                if next_offset is None:
                    break

            chapters = set()
            for hit in all_hits:
                if hit.payload and CHAPTER_IDENTIFIER_KEY in hit.payload:
                    chapter_val = hit.payload[CHAPTER_IDENTIFIER_KEY]
                    if isinstance(chapter_val, str) and chapter_val.strip():
                        chapters.add(chapter_val.strip())

            distinct_chapters = sorted(list(chapters))
            if distinct_chapters:
                print(f"     Found {len(distinct_chapters)} distinct chapter identifiers for '{book_filename}'.")
            else:
                print(f"     No distinct chapter identifiers found for '{book_filename}' with key '{CHAPTER_IDENTIFIER_KEY}'.")
            return distinct_chapters
        except Exception as e:
            print(f"ERROR getting distinct chapters for '{book_filename}': {type(e).__name__} {e}")
            return []

    async def generate_questions_rag(
        self,
        field: str,
        subject: str,
        num_questions_request: int,
        target_percentages: Dict[str, int],
        sample_pdf_filename: Optional[str],
        subject_book_filenames: Optional[List[str]],
    ) -> List[str]:
        print(f"*** RAG Generation Logic Called: Targeting {num_questions_request} questions for {field}/{subject}. ***")
        print(f"     Sources: SamplePDF='{sample_pdf_filename}', Books='{subject_book_filenames}', Percentages='{target_percentages}'")

        num_sample_target = int((target_percentages.get("sample", 0) / 100) * num_questions_request)
        num_books_target = int((target_percentages.get("books", 0) / 100) * num_questions_request)
        num_ai_target = int((target_percentages.get("ai", 0) / 100) * num_questions_request)

        current_sum = num_sample_target + num_books_target + num_ai_target
        delta = num_questions_request - current_sum
        if delta != 0:
            if num_books_target > 0 or (delta > 0 and subject_book_filenames and len(subject_book_filenames) > 0) : num_books_target += delta
            elif num_ai_target > 0 or delta > 0: num_ai_target += delta
            elif num_sample_target > 0 or (delta > 0 and sample_pdf_filename) : num_sample_target += delta
            else: num_ai_target += delta

        num_sample_target = max(0, num_sample_target)
        num_books_target = max(0, num_books_target)
        num_ai_target = max(0, num_ai_target)

        final_sum = num_sample_target + num_books_target + num_ai_target
        if final_sum != num_questions_request:
            num_ai_target += (num_questions_request - final_sum)
            num_ai_target = max(0, num_ai_target)
            if (num_sample_target + num_books_target + num_ai_target) != num_questions_request:
                 if num_questions_request > 0:
                    if num_books_target > 0 or (subject_book_filenames and len(subject_book_filenames) > 0):
                         num_books_target = num_questions_request; num_sample_target =0; num_ai_target = 0
                    elif num_sample_target > 0 or sample_pdf_filename:
                         num_sample_target = num_questions_request; num_books_target =0; num_ai_target = 0
                    else:
                         num_ai_target = num_questions_request; num_books_target=0; num_sample_target=0


        all_raw_questions: List[str] = []
        retrieved_context_for_ai_inspiration = ""

        print(f"   Adjusted Targets: sample={num_sample_target}, books={num_books_target}, ai={num_ai_target} for subject '{subject}'")

        if num_sample_target > 0 and sample_pdf_filename:
            print(f"   Processing Sample PDF: '{sample_pdf_filename}' for {num_sample_target} questions.")
            sample_context = await retrieve_relevant_chunks(field, "overall", sample_pdf_filename, "sample",
                                                            f"Content for {subject} sample questions from {sample_pdf_filename}", limit=15)
            if sample_context:
                print(f"     Retrieved sample_context length: {len(sample_context)} chars.")
                if len(retrieved_context_for_ai_inspiration) < 15000 : retrieved_context_for_ai_inspiration += f"Sample PDF Context ({sample_pdf_filename}):\n{sample_context}\n\n"

                extracted_sample_q = extract_questions_from_text(sample_context)
                added_from_extraction = min(len(extracted_sample_q), num_sample_target)
                all_raw_questions.extend(extracted_sample_q[:added_from_extraction])
                print(f"     Extracted {len(extracted_sample_q)} questions from sample PDF. Added {added_from_extraction} to main list.")

                remaining_sample_to_generate = num_sample_target - added_from_extraction
                if remaining_sample_to_generate > 0:
                    print(f"     Attempting to generate an additional {remaining_sample_to_generate} questions for sample PDF using LLM.")
                    prompt_sample = f"""Your task is to generate exactly {remaining_sample_to_generate} multiple-choice questions.
CRITICAL INSTRUCTION: You MUST base your questions EXCLUSIVELY on specific details, facts, or concepts found within the 'Retrieved Context' provided below.
Read the context carefully. Do NOT use any external knowledge or make assumptions beyond what is explicitly stated in the text.
Each part of the question (the question itself, all options A, B, C, D, and the single correct answer) must be directly and verifiably supported by the provided 'Retrieved Context'.
Avoid overly general questions. Focus on information that tests understanding of the material.
The questions should be in the style and cover topics found in the sample questions PDF for '{subject}'.

{self.MCQ_FORMAT_PROMPT_TEMPLATE}

Retrieved Context from sample PDF '{sample_pdf_filename}':
---
{sample_context}
---
"""
                    generated_sample_q = await generate_questions_llm(prompt_sample, remaining_sample_to_generate, "SamplePDF-Generated", temperature=DEFAULT_GENERATION_TEMPERATURE)
                    all_raw_questions.extend(generated_sample_q)
                    print(f"     LLM generated {len(generated_sample_q)} additional questions for sample PDF.")
            else:
                print(f"     No context retrieved for sample PDF {sample_pdf_filename}.")

        if num_books_target > 0 and subject_book_filenames:
            print(f"   Processing Books: {subject_book_filenames} for {num_books_target} questions.")
            num_books_available = len(subject_book_filenames)
            if num_books_available > 0:
                base_q_per_book = num_books_target // num_books_available
                remainder_q_per_book = num_books_target % num_books_available

                current_book_questions_count = 0
                for i, book_filename in enumerate(subject_book_filenames):
                    if current_book_questions_count >= num_books_target: break

                    num_q_this_book_target = base_q_per_book + (1 if i < remainder_q_per_book else 0)

                    if num_q_this_book_target == 0 and num_books_target > current_book_questions_count :
                        num_q_this_book_target = 1

                    if num_q_this_book_target == 0: continue

                    print(f"     Processing Book: '{book_filename}' for up to {num_q_this_book_target} questions.")
                    book_chapters = await self.get_distinct_chapters_for_book(field, subject, book_filename)

                    temp_questions_from_this_book = []

                    if book_chapters and len(book_chapters) > 0:
                        num_book_chapters_found = len(book_chapters)
                        random.shuffle(book_chapters)

                        chapters_to_sample_count = min(num_book_chapters_found, num_q_this_book_target)
                        if chapters_to_sample_count == 0 and num_q_this_book_target > 0 : chapters_to_sample_count = 1

                        selected_chapters = book_chapters[:chapters_to_sample_count]
                        num_selected_chapters_for_sampling = len(selected_chapters)

                        if num_selected_chapters_for_sampling > 0:
                            base_q_per_chapter = num_q_this_book_target // num_selected_chapters_for_sampling
                            remainder_q_per_chapter = num_q_this_book_target % num_selected_chapters_for_sampling

                            print(f"       '{book_filename}': Found {num_book_chapters_found} chapters. Will sample from {num_selected_chapters_for_sampling} chapters for {num_q_this_book_target} questions.")

                            for ch_idx, chapter_id in enumerate(selected_chapters):
                                if len(temp_questions_from_this_book) >= num_q_this_book_target: break

                                num_q_this_chapter_target = base_q_per_chapter + (1 if ch_idx < remainder_q_per_chapter else 0)
                                if num_q_this_chapter_target == 0 and len(temp_questions_from_this_book) < num_q_this_book_target : num_q_this_chapter_target = 1
                                if num_q_this_chapter_target == 0: continue

                                chunks_per_chapter_limit = max(2, 7 // num_selected_chapters_for_sampling) if num_selected_chapters_for_sampling > 0 else 4

                                query_text_chapter = f"Specific details, facts, and key concepts from chapter '{chapter_id}' in '{subject}' from book '{book_filename}' suitable for multiple-choice question generation"
                                chapter_context = await retrieve_relevant_chunks(
                                    field, subject, book_filename, "book",
                                    query_text_chapter,
                                    limit=chunks_per_chapter_limit,
                                    chapter_identifier=chapter_id
                                )
                                if chapter_context:
                                    print(f"         Retrieved chapter_context for '{chapter_id}' length: {len(chapter_context)} chars.")
                                    if len(retrieved_context_for_ai_inspiration) < 15000 : retrieved_context_for_ai_inspiration += f"Book '{book_filename}' Chapter '{chapter_id}' Context:\n{chapter_context}\n\n"
                                    prompt_chapter = f"""Your task is to generate exactly {num_q_this_chapter_target} multiple-choice questions.
CRITICAL INSTRUCTION: You MUST base your questions EXCLUSIVELY on specific details, facts, or concepts found within the 'Retrieved Context' provided below.
Read the context carefully. Do NOT use any external knowledge or make assumptions beyond what is explicitly stated in the text.
Each part of the question (the question itself, all options A, B, C, D, and the single correct answer) must be directly and verifiably supported by the provided 'Retrieved Context'.
Avoid overly general questions. Focus on information that tests understanding of the material.

{self.MCQ_FORMAT_PROMPT_TEMPLATE}

Retrieved Context from chapter '{chapter_id}' of book '{book_filename}' for subject '{subject}':
---
{chapter_context}
---
"""
                                    questions_from_chapter = await generate_questions_llm(prompt_chapter, num_q_this_chapter_target, f"BookCh-{book_filename[:10]}-{chapter_id[:10]}", temperature=DEFAULT_GENERATION_TEMPERATURE)
                                    temp_questions_from_this_book.extend(questions_from_chapter)
                                else:
                                    print(f"         No context for chapter '{chapter_id}' in '{book_filename}'.")
                        else:
                             print(f"       '{book_filename}': No chapters selected for sampling despite finding {num_book_chapters_found}. Fallback to whole book below if needed.")

                    if not temp_questions_from_this_book or len(temp_questions_from_this_book) < num_q_this_book_target:
                        needed_fallback_qs = num_q_this_book_target - len(temp_questions_from_this_book)
                        if needed_fallback_qs > 0:
                            print(f"       '{book_filename}': Chapter-based generation insufficient ({len(temp_questions_from_this_book)}/{num_q_this_book_target}). Using whole book context for remaining {needed_fallback_qs} questions.")
                            query_text_book_fallback = f"Specific details and key definitions about {subject} from the book {book_filename} suitable for multiple-choice question generation"
                            book_context_fallback = await retrieve_relevant_chunks(field, subject, book_filename, "book", query_text_book_fallback, limit=8)
                            if book_context_fallback:
                                print(f"         Retrieved book_context_fallback length: {len(book_context_fallback)} chars.")
                                if len(retrieved_context_for_ai_inspiration) < 15000 : retrieved_context_for_ai_inspiration += f"Book '{book_filename}' (Fallback Whole Context):\n{book_context_fallback}\n\n"
                                prompt_book_fallback = f"""Your task is to generate exactly {needed_fallback_qs} multiple-choice questions.
CRITICAL INSTRUCTION: You MUST base your questions EXCLUSIVELY on specific details, facts, or concepts found within the 'Retrieved Context' provided below.
Read the context carefully. Do NOT use any external knowledge or make assumptions beyond what is explicitly stated in the text.
Each part of the question (the question itself, all options A, B, C, D, and the single correct answer) must be directly and verifiably supported by the provided 'Retrieved Context'.
Avoid overly general questions. Focus on information that tests understanding of the material from book '{book_filename}' about subject '{subject}'.

{self.MCQ_FORMAT_PROMPT_TEMPLATE}

Retrieved Context from book '{book_filename}' (fallback):
---
{book_context_fallback}
---
"""
                                fallback_qs = await generate_questions_llm(prompt_book_fallback, needed_fallback_qs, f"BookFallback-{book_filename[:15]}", temperature=DEFAULT_GENERATION_TEMPERATURE)
                                temp_questions_from_this_book.extend(fallback_qs)
                            else:
                                print(f"         No context for book '{book_filename}' (fallback).")

                    all_raw_questions.extend(temp_questions_from_this_book)
                    current_book_questions_count += len(temp_questions_from_this_book)
                    print(f"     Generated {len(temp_questions_from_this_book)} questions from '{book_filename}'. Total book questions now: {current_book_questions_count}/{num_books_target}")

        num_ai_still_needed = num_questions_request - len(all_raw_questions)
        actual_ai_to_generate = 0
        if num_ai_target > 0 : actual_ai_to_generate = num_ai_target
        if num_ai_still_needed > 0 and len(all_raw_questions) < num_questions_request :
             actual_ai_to_generate = max(actual_ai_to_generate, num_ai_still_needed)

        actual_ai_to_generate = min(actual_ai_to_generate, num_questions_request - len(all_raw_questions))
        actual_ai_to_generate = max(0, actual_ai_to_generate)

        if actual_ai_to_generate > 0:
            print(f"   Processing AI Novel Questions: Targeting {actual_ai_to_generate} questions.")
            context_for_ai_final = retrieved_context_for_ai_inspiration.strip()
            if not context_for_ai_final:
                context_for_ai_final = "No specific text context was retrieved from other sources. Generate general knowledge questions based on the subject and field."

            max_context_len_inspiration = 15000
            if len(context_for_ai_final) > max_context_len_inspiration:
                print(f"     Truncating context for AI novel inspiration from {len(context_for_ai_final)} to {max_context_len_inspiration} chars.")
                context_for_ai_final = context_for_ai_final[:max_context_len_inspiration]
            print(f"     Length of context for AI novel inspiration: {len(context_for_ai_final)} chars.")
            prompt_ai = f"""Generate exactly {actual_ai_to_generate} novel multiple-choice questions about '{subject}' in the field '{field}'.
These questions should be original and test understanding, inspired by the provided context but NOT directly copied or solely based on it.
{self.MCQ_FORMAT_PROMPT_TEMPLATE}
Use this context for inspiration if helpful:
---
{context_for_ai_final}
---
"""
            ai_questions = await generate_questions_llm(prompt_ai, actual_ai_to_generate, "AI-Novel-RAG", temperature=AI_NOVEL_GENERATION_TEMPERATURE)
            all_raw_questions.extend(ai_questions)
            print(f"     Generated {len(ai_questions)} AI novel questions.")

        print(f"   Collected {len(all_raw_questions)} questions before final adjustment for request of {num_questions_request}.")
        random.shuffle(all_raw_questions)

        if len(all_raw_questions) > num_questions_request:
            all_raw_questions = all_raw_questions[:num_questions_request]
            print(f"   Truncated to {len(all_raw_questions)} questions.")
        elif len(all_raw_questions) < num_questions_request:
            needed_padding = num_questions_request - len(all_raw_questions)
            print(f"   Need {needed_padding} more questions for padding. Attempting AI generation for padding.")
            if needed_padding > 0 :
                padding_context_inspiration = retrieved_context_for_ai_inspiration[:8000].strip()
                if not padding_context_inspiration: padding_context_inspiration = "Generate general knowledge questions."
                print(f"     Length of context for padding inspiration: {len(padding_context_inspiration)} chars.")
                prompt_padding = f"""Generate exactly {needed_padding} ADDITIONAL novel multiple-choice questions about '{subject}' in field '{field}'.
Ensure these are different from typical examples and try to be creative.
{self.MCQ_FORMAT_PROMPT_TEMPLATE}
Context (if any was retrieved earlier, for general inspiration only):
---
{padding_context_inspiration}
---
"""
                padding_questions = await generate_questions_llm(prompt_padding, needed_padding, "Padding-AI-RAG", temperature=AI_NOVEL_GENERATION_TEMPERATURE)
                all_raw_questions.extend(padding_questions)
                print(f"     Generated {len(padding_questions)} padding questions.")
                random.shuffle(all_raw_questions)
                if len(all_raw_questions) > num_questions_request:
                    all_raw_questions = all_raw_questions[:num_questions_request]


        print(f"--- Returning final {len(all_raw_questions)} questions for {field}/{subject} for this call ---")
        return all_raw_questions

# Create the APIRouter instance
router = APIRouter(
    prefix="/question-gen",
    tags=["Question Generation"],
    # dependencies=[Depends(get_current_admin)], # Add authentication dependency here if needed for all routes
)

# Instantiate the RAGQuestionGenerator class
rag_generator_instance = RAGQuestionGenerator()
if not generation_model or not qdrant_client:
     print("WARNING: Question generator instance may not function correctly due to uninitialized clients.")


# Define the FastAPI endpoint using @router.post
@router.post("/generate_questions_rag")
async def generate_questions_rag_endpoint(
    field: str = Body(...),
    subject: str = Body(...),
    num_questions_request: int = Body(...),
    target_percentages: Dict[str, int] = Body(...),
    sample_pdf_filename: Optional[str] = Body(None),
    subject_book_filenames: Optional[List[str]] = Body(None),
    # Add authentication dependency here if needed for THIS specific endpoint
    # current_admin: User = Depends(get_current_admin) # Make sure User and get_current_admin are imported or accessible
) -> List[str]:
    """
    Generates a specified number of MCQs using RAG.
    Accessible at POST /question-gen/generate_questions_rag.
    Requires valid request body parameters for generation.
    """
    print("Received POST request at /question-gen/generate_questions_rag")

    # Check if the generator instance was successfully created (clients might have failed)
    if rag_generator_instance is None:
        print("ERROR: Question generator instance is None.")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Question generator not initialized correctly.")

    # Check if underlying clients are available before attempting generation
    if not generation_model:
         print("ERROR: Gemini model is not initialized.")
         raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="AI generation service not available.")
    if not qdrant_client:
         print("ERROR: Qdrant client is not initialized.")
         raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Knowledge retrieval service not available.")


    try:
        questions = await rag_generator_instance.generate_questions_rag(
             field=field,
             subject=subject,
             num_questions_request=num_questions_request,
             target_percentages=target_percentages,
             sample_pdf_filename=sample_pdf_filename,
             subject_book_filenames=subject_book_filenames
        )
        return questions
    except Exception as e:
        print(f"Error during question generation: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Question generation failed: {e}")


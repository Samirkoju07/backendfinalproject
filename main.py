import asyncio
from datetime import datetime, timedelta, timezone
import os
import re
import time
import traceback
import uuid
from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, Form, Request, Response, UploadFile, WebSocket, WebSocketDisconnect, HTTPException, Depends,status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorCollection,AsyncIOMotorGridFSBucket
import httpx
from typing import Any, List, Optional, Dict, Union
import pdfplumber
import aiofiles 
from pymongo.errors import PyMongoError
from pydantic import BaseModel, ConfigDict, EmailStr, Field, ValidationError
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import Distance, VectorParams, PointStruct
import google.generativeai as genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from jose import JWTError
import jwt
from PIL import Image
import pytesseract
from io import BytesIO
from passlib.context import CryptContext
from bson import ObjectId
from bson.errors import InvalidId
from tenacity import retry, wait_random_exponential, stop_after_attempt
load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "mock_test_content")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "models/text-embedding-004")
CHAPTER_IDENTIFIER_KEY = os.getenv("QDRANT_CHAPTER_KEY", "chapter_identifier")
BACKEND_BASE_URL = os.getenv("BACKEND_BASE_URL", "http://localhost:8000")
UPLOAD_DIR = "uploaded_files"
UPLOAD_FOLDER = "static/uploads"

QUESTION_GENERATION_URL = os.getenv("QUESTION_GENERATION_URL", "http://localhost:8001")
gemini_model = genai.GenerativeModel('gemini-2.0-flash')

app = FastAPI()

origins = [
    "http://localhost:3000", 
    "http://192.168.31.6:3000",
    "https://mocktestfrontend.onrender.com"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    mongo_client = AsyncIOMotorClient(MONGO_URI)
    db = mongo_client["mock_test_db"]
    users_collection = db["users"]
    fields_collection = db["fields"]
    question_collection = db["generated_questions"] 
    question_sets_collection = db["question_sets"]
    test_results_collection = db["test_results"] 
    test_results_collection1 = db["test_resultsep"] 
    exam_notices_collection = db["exam_notices"]
    homepage_content =db["homepage_content"]
    homepage_content_collection = db["homepage_content"]
    payments_collection = db["payments"] 
    settings_collection = db["settings"]
    collection = db["codes"]
    bookupload = db["bookupload"] 
    fs = AsyncIOMotorGridFSBucket(db)
    print(f"Attempting direct connection to MongoDB: {MONGO_URI} Database: mock_test_db")
except Exception as e:
    print(f'Ftal Error: couldnot initialize mongodb connectio: {e} ')

SECRET_KEY = os.getenv("JWT_SECRET_KEY")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_SECONDS = 60 * 400 
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

@app.get("/")
async def read_root():
    return {"message": "mock test app is running!"}
def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password):
    return pwd_context.hash(password)

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_SECONDS))
    to_encode.update({"exp": expire.timestamp()}) 
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


class User(BaseModel):
    id: Optional[str] = Field(alias="_id") 
    username: str
    email: str
    password: str 
    role: str 
    phone_number: str 
    national_id_card_number: str
    has_paid: bool = False
    seen_question_sets: Dict[str, List[str]] = {}
    
    model_config = {
        "populate_by_name": True, 
        "arbitrary_types_allowed": True 
    }

class UserOut(BaseModel):
    id: str = Field(alias="_id") 
    username: str
    email: str
    role: str
    phone_number: str
    national_id_card_number: str
    has_paid: bool
    seen_question_sets: Dict[str, List[str]] = {}
    model_config = {
        "populate_by_name": True,
        "arbitrary_types_allowed": True
    }

class UserCreate(BaseModel):
    username: str
    email: str
    password: str
    phone_number: str 
    national_id_card_number: str 
    role: str = "student" 

class UserLogin(BaseModel):
    email: EmailStr
    password: str

class PaymentSettings(BaseModel):
    id: Optional[str] = Field(alias="_id", default=None)
    setting_name: str = "esewa_payment_amount"
    value: float 

class PaymentRecordCreate(BaseModel):
    user_id: str
    transaction_uuid: str
    total_amount: float
    status: str 
    transaction_code: Optional[str] = None
    paid_at: datetime = Field(default_factory=datetime.utcnow)

class PaymentRecord(PaymentRecordCreate):
     id: Optional[str] = Field(alias="_id", default=None)
     model_config = {"populate_by_name": True}

class CodeUpdate(BaseModel):
    code: str

class CodeCheck(BaseModel):
    code: str

class TokenData(BaseModel):
    email: Optional[str] = None
    role: Optional[str] = None
    user_id: Optional[str] = None
    has_paid: Optional[bool] = None

class ExamNoticeBase(BaseModel):
    name: str = Field(..., description="Name of the exam")
    schedule: datetime = Field(..., description="Date and time of the exam")
    location: str = Field(..., description="Location of the exam (e.g., Room number, Building)")
    description: Optional[str] = Field(None, description="Optional additional details about the notice")

class ExamNotice(ExamNoticeBase):
    id: str = Field(alias="_id", description="Unique identifier for the notice")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = {
        "populate_by_name": True, 
        "json_encoders": {ObjectId: str, datetime: lambda dt: dt.isoformat()} 
    }
class QuestionOption(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())) 
    text: str

class QuestionModel(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4())) 
    question_text: str
    options: List[QuestionOption] 
    correct_option_id: str 
    field: str
    subject: str
    source: Optional[str] = None 

    model_config = {"populate_by_name": True}


class QuestionSet(BaseModel):
    id: str = Field(alias="_id", default_factory=lambda: str(uuid.uuid4())) 
    field: str
    questions: List[QuestionModel]
    created_at: Optional[datetime] = None 

    model_config = {"populate_by_name": True}


class SaveQuestionsRequest(BaseModel):
    field: str
    questions: List[QuestionModel] 

class TestSubmission(BaseModel):
    test_id: str 
    student_id: str 
    student_name: str 
    answers: Dict[str, str]

class TestResult(BaseModel):
    id: Optional[str] = Field(alias="_id", default=None) 
    student_id: str
    student_name: str
    question_set_id: str
    answers: Dict[str, str]
    score: int
    total_questions: int
    submission_time: datetime

    model_config = {
        "populate_by_name": True,
        "arbitrary_types_allowed": True, 
    }

try:
    genai.configure(api_key=GOOGLE_API_KEY)
except Exception as e:
    print(f"ERROR configuring Gemini in main.py: {e}")

qdrant_client = None
try:
    qdrant_client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY, 
        timeout=60
    )
    vector_size = 768 

    try:
        qdrant_client.get_collection(collection_name=QDRANT_COLLECTION_NAME)
    except Exception:
        qdrant_client.recreate_collection(
            collection_name=QDRANT_COLLECTION_NAME,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
        )
        try:
             qdrant_client.create_payload_index(QDRANT_COLLECTION_NAME, field_name="field", field_schema=models.PayloadSchemaType.KEYWORD)
        except Exception as index_e:
             print(f"Warning: Could not create payload index for 'field': {index_e}")

        try:
            qdrant_client.create_payload_index(QDRANT_COLLECTION_NAME, field_name="subject", field_schema=models.PayloadSchemaType.KEYWORD)
        except Exception as index_e:
            print(f"Warning: Could not create payload index for 'subject': {index_e}")

        try:
            qdrant_client.create_payload_index(QDRANT_COLLECTION_NAME, field_name="source_filename", field_schema=models.PayloadSchemaType.KEYWORD)
        except Exception as index_e:
            print(f"Warning: Could not create payload index for 'source_filename': {index_e}")

        try:
            qdrant_client.create_payload_index(QDRANT_COLLECTION_NAME, field_name=CHAPTER_IDENTIFIER_KEY, field_schema=models.PayloadSchemaType.KEYWORD)
        except Exception as index_e:
            print(f"Warning: Could not create payload index for '{CHAPTER_IDENTIFIER_KEY}': {index_e}")

except Exception as e:
    print(f"ERROR configuring Qdrant client: {e}")
    qdrant_client = None 

FILTER_KEYWORDS = [
    r'^publisher', r'^published by', r'^copyright', r'isbn',
    r'facebook\.com',
    r'\bpublisher\b.*',
    r'\bpublished by\b.*',
    r'\bauthor\b.*',
    r'\billustrator\b.*',
    r'\bdistributor\b.*',
    r'\bwww\..*\.com',
    r'\.com', r'\.np',
    r'janak education materials centre',
    r'curriculum development centre',
    r'government of nepal',
    r'ratna pustak',
    r'everest book house',
    r'kasthamandap pustak',
    r'nepal book centre',
    r'rajendra pd\. koirala',
    r'all rights reserved',
    r'first edition', r'second edition',
    r'printed in nepal',
    r'layout design', r'cover design',
    r'price rs\.',
    r'\d{1,2} pages?',
    r'contact[:\s]', r'email[:\s]', r'phone[:\s]',
]

FILTER_REGEX = re.compile(r'|'.join(FILTER_KEYWORDS), re.IGNORECASE | re.MULTILINE)

SECTION_HEADINGS = [
    r'table of contents', r'contents', r'preface', r'foreword',
    r'acknowledgements', r'introduction', r'literature review',
    r'references', r'bibliography', r'index', r'list of figures',
    r'list of tables', r'appendix', r'glossary', r'solution(s)?',
    r'answer(s)?',
]
SECTION_HEADING_REGEX = re.compile(r'|'.join(SECTION_HEADINGS), re.IGNORECASE)

CHAPTER_REGEX = re.compile(
    r"^(Chapter|Unit|Lesson|Section|Part)\s+\d[\d\.]*\s*[:\-–—]?\s*(.*)",
    re.IGNORECASE | re.MULTILINE
)

def is_likely_heading(text: str) -> bool:
    if not text.strip():
       return False
    if CHAPTER_REGEX.match(text.strip()):
       return True
    return len(text) < 80 and (
       text.isupper() or
       text.istitle() or
       text.endswith(':') or
       re.match(r'^\d+(\.\d+)*\s+[A-Z]', text)
    )

def remove_sections(text: str) -> str:
    lines = text.split('\n')
    filtered_lines = []
    in_blocked_section = False
    for line in lines:
       stripped_line = line.strip()

       if SECTION_HEADING_REGEX.search(stripped_line) and is_likely_heading(stripped_line):
         if not CHAPTER_REGEX.match(stripped_line):
          in_blocked_section = True
          continue

       if in_blocked_section:
         if CHAPTER_REGEX.match(stripped_line) and is_likely_heading(stripped_line):
          in_blocked_section = False
         else:
          continue

       if not in_blocked_section and not FILTER_REGEX.match(stripped_line):
         filtered_lines.append(line)

    return "\n".join(filtered_lines)


async def extract_text_from_pdf(file_path: str) -> str:
    text = ""
    try:
       with pdfplumber.open(file_path) as pdf:
         for page in pdf.pages:
          page_text = page.extract_text()
          if page_text:
              text += page_text + "\n"
    except Exception as e:
       print(f"Error reading PDF with pdfplumber text extraction: {e}")

    if len(text.strip()) < 100:
       text = ""
       try:
         with open(file_path, 'rb') as f:
          pdf_bytes = f.read()
         with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
          for i, page in enumerate(pdf.pages):
              try:
                 im = page.to_image(resolution=300)
                 img = Image.open(BytesIO(im.original.tobytes())).convert("L")
                 page_text = pytesseract.image_to_string(img, lang='eng')
                 text += page_text + "\n"
              except Exception as ocr_e:
                 print(f"Error during OCR on page {i+1} of {os.path.basename(file_path)}: {ocr_e}")
       except Exception as e:
         print(f"Error during OCR PDF processing for {os.path.basename(file_path)}: {e}")

    return text

async def extract_and_filter_pdf_text(file_path: str) -> str:
    if not os.path.exists(file_path):
       return ""
    try:
       full_text = await extract_text_from_pdf(file_path)
       if not full_text.strip():
         return ""

       text_without_sections = remove_sections(full_text)

       lines = text_without_sections.split('\n')
       filtered_lines = [line for line in lines if not FILTER_REGEX.match(line.strip())]

       cleaned_text = "\n".join(filtered_lines).strip()

       if not cleaned_text:
         return ""

       return cleaned_text

    except Exception as e:
       return ""

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    length_function=len,
)

async def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Generates embeddings for a list of text chunks using the configured Gemini model,
    batching requests and including error handling for individual batches.
    """
    if not texts:
        return []

    embeddings = [] 
    batch_size = 100 

    try: 
        for i in range(0, len(texts), batch_size):
            text_batch = texts[i:i + batch_size]
            if not text_batch:
                continue 

            try: 
                result = genai.embed_content(
                    model=EMBEDDING_MODEL_NAME,
                    content=text_batch,
                    task_type="RETRIEVAL_DOCUMENT" 
                )

                if result and 'embedding' in result:
                    embeddings.extend(result['embedding'])
                else:
                    print(f"Warning: API call for batch starting with '{text_batch[0][:50]}...' succeeded but returned no valid 'embedding'.")

            except Exception as batch_e: # Catch specific exceptions for this batch
                print(f"ERROR embedding batch {i // batch_size + 1} (starting '{text_batch[0][:50]}...'): {batch_e}")
    except Exception as e: # Outer except block to catch errors not caught by the inner try
        print(f"ERROR during overall text embedding process: {e}")
        return [] # Return an empty list to signal a complete failure

    return embeddings

def detect_chapters_with_positions(text: str) -> List[Dict[str, Any]]:
    chapters = []
    matches = list(CHAPTER_REGEX.finditer(text))

    first_chapter_start = matches[0].start() if matches else len(text)
    if first_chapter_start > 0:
       intro_end = first_chapter_start
       intro_text = text[:intro_end].strip()
       if len(intro_text) > 50:
         chapters.append({"title": "Introduction/Preface", "start": 0, "end": intro_end})

    for i, match in enumerate(matches):
       marker = match.group(1).strip()
       name_suffix = match.group(2).strip() if match.group(2) else ""
       title = f"{marker} {name_suffix}".strip()
       if not title:
         title = marker

       start_index = match.start()

       end_index = matches[i+1].start() if i+1 < len(matches) else len(text)

       chapters.append({"title": title, "start": start_index, "end": end_index})

    if not chapters and text.strip():
       return [{"title": "Full Document", "start": 0, "end": len(text)}]

    return chapters

async def index_pdf_content(file_path: str, field: str, subject: str, source_type: str):
    if not qdrant_client:
       return
    if not os.path.exists(file_path):
       return

    if source_type == "sample":
       filename = os.path.basename(file_path)
       text = await extract_and_filter_pdf_text(file_path)
       if not text:
         return
       chunks = text_splitter.split_text(text)
       if not chunks:
         return

       embeddings = await embed_texts(chunks)

       if not embeddings or len(embeddings) != len(chunks):
         return

       points_to_insert = []
       for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
         point_id = str(uuid.uuid4())
         payload = {
          "field": field,
          "subject": subject,
          "source_filename": filename,
          "source_type": source_type,
          "chunk_index": i,
          "text": chunk
         }
         points_to_insert.append(PointStruct(id=point_id, vector=embedding, payload=payload))

       if points_to_insert:
         try:
          qdrant_client.upsert(
              collection_name=QDRANT_COLLECTION_NAME,
              points=points_to_insert,
              wait=True
          )
         except Exception as e:
          print(f"ERROR upserting sample points to Qdrant for {filename}: {e}")
       return

    filename = os.path.basename(file_path)

    full_cleaned_text = await extract_and_filter_pdf_text(file_path)
    if not full_cleaned_text:
       return

    detected_chapters = detect_chapters_with_positions(full_cleaned_text)
    if not detected_chapters:
       detected_chapters = [{"title": "Full Document", "start": 0, "end": len(full_cleaned_text)}]

    chunks_with_char_index = []
    current_char_index = 0
    for chunk in text_splitter.split_text(full_cleaned_text):
       start_index = full_cleaned_text.find(chunk, current_char_index)
       if start_index == -1:
         continue

       chunks_with_char_index.append((chunk, start_index))
       current_char_index = start_index + len(chunk)

    if not chunks_with_char_index:
       return

    chunks_only = [chunk for chunk, _ in chunks_with_char_index]
    embeddings = await embed_texts(chunks_only)

    if not embeddings or len(embeddings) != len(chunks_with_char_index):
       return

    points_to_insert = []
    current_chapter_title = detected_chapters[0]['title'] if detected_chapters else "Unknown"
    chapter_index = 0

    for i, (chunk, chunk_start_index) in enumerate(chunks_with_char_index):
       while chapter_index < len(detected_chapters) - 1 and \
         chunk_start_index >= detected_chapters[chapter_index + 1]['start']:
         chapter_index += 1
       current_chapter_title = detected_chapters[chapter_index]['title']

       point_id = str(uuid.uuid4())
       payload = {
         "field": field,
         "subject": subject,
         "source_filename": filename,
         "source_type": source_type,
         "chunk_index": i,
         "text": chunk,
         CHAPTER_IDENTIFIER_KEY: current_chapter_title
       }
       if not isinstance(payload[CHAPTER_IDENTIFIER_KEY], str):
         payload[CHAPTER_IDENTIFIER_KEY] = str(payload[CHAPTER_IDENTIFIER_KEY])

       points_to_insert.append(PointStruct(id=point_id, vector=embeddings[i], payload=payload))


    if points_to_insert:
       try:
         qdrant_client.upsert(
          collection_name=QDRANT_COLLECTION_NAME,
          points=points_to_insert,
          wait=True
         )
       except Exception as e:
         print(f"ERROR upserting points to Qdrant for {filename}: {e}")
    else:
       print(f"No points to insert for {filename} after processing.")

class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[WebSocket, Dict] = {} 
        self.session_to_websocket: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        client_ip = websocket.client.host if websocket.client else "Unknown IP"
        self.active_connections[websocket] = {"user": None, "ip": client_ip, "session_id": None}

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            conn_info = self.active_connections.pop(websocket)
            user = conn_info.get("user", "Unknown User")
            ip = conn_info.get("ip", "Unknown IP")
            session_id = conn_info.get("session_id")

            if session_id and session_id in self.session_to_websocket and self.session_to_websocket[session_id] == websocket:
                 del self.session_to_websocket[session_id]


    async def process_and_broadcast(self, websocket: WebSocket, data: dict):
        user = data.get("user")
        event_type = data.get("type", "unknown")
        session_id = data.get("sessionId") 

        connection_info = self.active_connections.get(websocket)
        if connection_info:
            if connection_info["session_id"] is None and session_id:
                connection_info["session_id"] = session_id
                self.session_to_websocket[session_id] = websocket
                if connection_info["user"] is None and user:
                     connection_info["user"] = user

            if user and connection_info["user"] is None:
                 connection_info["user"] = user

            ip_address = connection_info.get("ip", "Unknown IP")
            associated_user = connection_info.get("user", "Unknown User")
        else:
            ip_address = "Unknown IP"
            associated_user = user if user else "Unknown User"


        message_to_broadcast = {
            "type": event_type,
            "user": associated_user,
            "ip": ip_address,
            "sessionId": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "original_data": data
        }

        await self.broadcast(message_to_broadcast)

    async def broadcast(self, message: dict):
        connections_to_remove = []
        for connection in list(self.active_connections.keys()):
            try:
                await connection.send_json(message)
            except RuntimeError:
                connections_to_remove.append(connection)
            except Exception as e:
                 connections_to_remove.append(connection)


        for connection in connections_to_remove:
             try:
                 self.disconnect(connection)
             except Exception as e:
                  pass 


manager = ConnectionManager()

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_json()
            await manager.process_and_broadcast(websocket, data)
    except WebSocketDisconnect as e:
        session_id = manager.active_connections.get(websocket, {}).get("session_id")
        user = manager.active_connections.get(websocket, {}).get("user", "Unknown User")
        ip = manager.active_connections.get(websocket, {}).get("ip", "Unknown IP")
        
        disconnect_message = {
            "type": "disconnected",
            "user": user,
            "ip": ip,
            "sessionId": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "original_data": {"code": e.code, "reason": e.reason}
        }
        await manager.broadcast(disconnect_message)

        manager.disconnect(websocket)

    except Exception as e:
        session_id = manager.active_connections.get(websocket, {}).get("session_id")
        user = manager.active_connections.get(websocket, {}).get("user", "Unknown User")
        ip = manager.active_connections.get(websocket, {}).get("ip", "Unknown IP")
        
        error_message = {
            "type": "websocket-error",
            "user": user,
            "ip": ip,
            "sessionId": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "original_data": {"error": str(e), "traceback": traceback.format_exc()}
        }
        await manager.broadcast(error_message)
        manager.disconnect(websocket)

async def get_current_user_from_cookie(request: Request) -> User:
    token = request.cookies.get("access_token")

    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"}, 
    )

    if token is None:
        raise credentials_exception

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub") 
        role: str = payload.get("role")
        user_id: str = payload.get("user_id")

        if email is None or role is None or user_id is None:
            raise credentials_exception

        try:
            user_obj_id = ObjectId(user_id)
        except InvalidId:
            raise credentials_exception

        user_db = await users_collection.find_one({"_id": user_obj_id})

        if user_db is None:
            raise credentials_exception

        if user_db.get("email") != email or user_db.get("role") != role:
             raise credentials_exception

        user_model_data = {**user_db, "_id": str(user_db["_id"]), "has_paid": user_db.get("has_paid", False)}
        return User.model_validate(user_model_data)

    except JWTError as e:
        raise credentials_exception
    except ValidationError as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Error processing user data")
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error during authentication")

async def get_current_admin(current_user: User = Depends(get_current_user_from_cookie)) -> User:
    if current_user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Operation not permitted: Requires admin privileges")
    return current_user

phone_number_pattern = re.compile(r'^\d{10}$')
@app.post("/users/studentregister")
async def register_user(user: UserCreate):
    if await users_collection.find_one({"email": user.email}):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Email already exists")
    if await users_collection.find_one({"username": user.username}):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Username already exists")

    if not phone_number_pattern.match(user.phone_number):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Phone number must be exactly 10 digits")

    if await users_collection.find_one({"phone_number": user.phone_number}):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Phone number already registered")

    if await users_collection.find_one({"national_id_card_number": user.national_id_card_number}):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="National ID Card Number already registered")

    hashed_password = get_password_hash(user.password)
    user_data = user.model_dump()
    user_data["password"] = hashed_password
    user_data["has_paid"] = False
    user_data["seen_question_sets"] = {}
    user_data["role"] = "student"  

    insert_result = await users_collection.insert_one(user_data)
    inserted_user_data = user.model_dump()
    inserted_user_data['id'] = str(insert_result.inserted_id)
    inserted_user_data['has_paid'] = False
    del inserted_user_data['password']
    return inserted_user_data

@app.post("/users/register")
async def register_user(user: UserCreate):
    if await users_collection.find_one({"email": user.email}):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Email already exists")
    if await users_collection.find_one({"username": user.username}):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Username already exists")

    if not phone_number_pattern.match(user.phone_number):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Phone number must be exactly 10 digits")

    if await users_collection.find_one({"phone_number": user.phone_number}):
          raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Phone number already registered")

    if await users_collection.find_one({"national_id_card_number": user.national_id_card_number}):
          raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="National ID Card Number already registered")

    hashed_password = get_password_hash(user.password)
    user_data = user.model_dump() 
    user_data["password"] = hashed_password
    user_data["has_paid"] = False 
    user_data["seen_question_sets"] = {} 

    valid_roles = ["admin", "student"]
    if user_data["role"] not in valid_roles:
          raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid role. Must be one of: {', '.join(valid_roles)}")
    insert_result = await users_collection.insert_one(user_data)
    inserted_user_data = user.model_dump()
    inserted_user_data['id'] = str(insert_result.inserted_id)
    inserted_user_data['has_paid'] = False 
    del inserted_user_data['password'] 
    return inserted_user_data

@app.post("/users/login")
async def login_user(user: UserLogin, response: Response):

    db_user = await users_collection.find_one({"email": user.email})
    if not db_user or not verify_password(user.password, db_user.get("password")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_has_paid = db_user.get("has_paid", False)
    user_id_str = str(db_user["_id"])

    token_data = {
        "sub": db_user["email"],
        "role": db_user["role"],
        "username": db_user["username"],
        "user_id": user_id_str,
    }

    access_token_expires = timedelta(seconds=ACCESS_TOKEN_EXPIRE_SECONDS)
    access_token = create_access_token(
        data=token_data,
        expires_delta=access_token_expires
    )

    # Determine if secure cookies should be used (based on environment variable)
    use_secure_cookies = os.getenv("SECURE_COOKIES", "False").lower() == "true"

    response.set_cookie(
        key="access_token",
        value=access_token,
        httponly=True,
        secure=use_secure_cookies, # Set Secure=True if SECURE_COOKIES is "true"
        # FIX: Set SameSite=None when Secure=True to allow cross-site sending
        # Otherwise, keep it Lax or Strict depending on your needs for HTTP
        samesite="None" if use_secure_cookies else "Lax",
        max_age=ACCESS_TOKEN_EXPIRE_SECONDS,
        expires=datetime.now(timezone.utc) + access_token_expires,
        path="/"
    )
    return {
        "user_id": user_id_str,
        "username": db_user["username"],
        "role": db_user["role"],
        "has_paid": user_has_paid,
    }

@app.get("/users/me", response_model=UserOut)
async def read_users_me(current_user: User = Depends(get_current_user_from_cookie)):
    """
    Get the currently authenticated user's details.
    Returns data matching the UserOut model (password excluded).
    """
    return current_user

@app.get("/users/by-role", response_model=Dict[str, List[UserOut]])
async def get_users_by_role(current_user: User = Depends(get_current_admin)):
    """
    Get all users grouped by their role (e.g., student, admin).
    Only accessible to admin users.
    """
    cursor = users_collection.find({})
    users = []
    async for user in cursor:
        user["_id"] = str(user["_id"])
        user["has_paid"] = user.get("has_paid", False)
        users.append(user)

    # Group users by role
    grouped_users: Dict[str, List[UserOut]] = {}
    for user in users:
        role = user.get("role", "unknown")
        user_out = UserOut(**user)
        grouped_users.setdefault(role, []).append(user_out)

    return grouped_users

@app.post("/users/logout")
async def logout_user(response: Response): 
    """
    Logout the current user by clearing the authentication cookie.
    This endpoint does not require prior authentication.
    """
    response.set_cookie(
        key="access_token",
        value="",
        httponly=True,
        secure=os.getenv("SECURE_COOKIES", "False").lower() == "true",
        samesite="Lax",
        max_age=0, # Immediately expires the cookie
        expires=datetime.now(timezone.utc) - timedelta(days=1), # Explicitly set an expired date
        path="/"
    )
    return {"message": "Logout successful"}

#react native ko lagi login
@app.post("/usernative/login")
async def login_user(user: UserLogin, response: Response):
    """
    Log in an existing user, set JWT token as HttpOnly cookie,
    and return user details (excluding token) and payment status in body.
    Only allows login if the user has_paid: True.
    """
    db_user = await users_collection.find_one({"email": user.email})
    if not db_user or not verify_password(user.password, db_user.get("password")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_has_paid = db_user.get("has_paid", False)

    if not user_has_paid:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account requires payment to access services. Please complete your payment.",
            headers={"WWW-Authenticate": "Bearer"}, 
        )

    user_id_str = str(db_user["_id"])

    token_data = {
        "sub": db_user["email"],
        "role": db_user["role"],
        "username": db_user["username"],
        "user_id": user_id_str,
    }

    access_token_expires = timedelta(seconds=ACCESS_TOKEN_EXPIRE_SECONDS)
    access_token = create_access_token(
        data=token_data,
        expires_delta=access_token_expires
    )

    response.set_cookie(
        key="access_token",
        value=access_token,
        httponly=True,    
        secure=os.getenv("SECURE_COOKIES", "False").lower() == "true", 
        samesite="Lax",    # Recommended for CSRF protection. Use "Strict" if cross-site requests are not expected.
        max_age=ACCESS_TOKEN_EXPIRE_SECONDS, # Set cookie expiration matching token expiration
        expires=datetime.now(timezone.utc) + access_token_expires, # Also set the absolute expiry date
        path="/" # Adjust path if necessary, '/' makes it available to all paths
    )
    return {
        "user_id": user_id_str,
        "username": db_user["username"],
        "role": db_user["role"],
        "has_paid": user_has_paid,
    }
@app.post("/admin/set-code", dependencies=[Depends(get_current_admin)])
async def set_code(code_update: CodeUpdate):
    await collection.delete_many({})  
    await collection.insert_one({"code": code_update.code})
    return {"message": "Access code updated."}

@app.post("/student/check-code")
async def check_code(code_check: CodeCheck):
    record = await collection.find_one({})
    if not record:
        raise HTTPException(status_code=404, detail="No access code set.")
    if record["code"] == code_check.code:
        return {"access": True}
    else:
        return {"access": False}

@app.put("/admin/settings/payment-amount", status_code=200, dependencies=[Depends(get_current_admin)])
async def set_payment_amount(
    amount_data: dict = Body(...),  
):
    try:
        new_amount = float(amount_data.get("value"))
        if new_amount <= 0:
            raise ValueError("Amount must be positive")
    except (TypeError, ValueError, AttributeError):
         raise HTTPException(status_code=400, detail="Invalid amount value provided. Send as {'value': amount}.")

    await settings_collection.update_one(
        {"setting_name": "esewa_payment_amount"},
        {"$set": {"value": new_amount}},
        upsert=True 
    )
    return {"message": "Payment amount updated successfully", "new_amount": new_amount}

@app.get("/settings/payment-amount", response_model=PaymentSettings)
async def get_payment_amount():
    setting = await settings_collection.find_one({"setting_name": "esewa_payment_amount"})

    if not setting:
        default_amount = 10.0
        default_setting_data = {"setting_name": "esewa_payment_amount", "value": default_amount}
        insert_result = await settings_collection.insert_one(default_setting_data)
        setting = await settings_collection.find_one({"_id": insert_result.inserted_id})
        if not setting:
             raise HTTPException(status_code=500, detail="Failed to retrieve default settings after insertion.")
    setting_dict = dict(setting)
    setting_dict['_id'] = str(setting_dict['_id'])

    return PaymentSettings(**setting_dict)


class EsewaSuccessData(BaseModel):
    transaction_uuid: str
    total_amount: float
    transaction_code: str 
    status: str 
    
@app.post("/payments/success", status_code=201)
async def record_payment_success(
    esewa_data: EsewaSuccessData,
    current_user: User = Depends(get_current_user_from_cookie) 
):

    if esewa_data.status.upper() != "COMPLETE": 
         raise HTTPException(status_code=400, detail="Payment status is not complete.")

    existing_payment = await payments_collection.find_one({
        "user_id": current_user.id,
        "transaction_uuid": esewa_data.transaction_uuid
    })
    if existing_payment:
        print(f"Duplicate payment attempt ignored for user {current_user.id}, uuid {esewa_data.transaction_uuid}")
        updated_user = await users_collection.find_one({"_id": ObjectId(current_user.id)})
        return {
            "message": "Payment already recorded",
            "user_id": current_user.id,
            "has_paid": updated_user.get("has_paid", False) 
         }

    payment_record = PaymentRecordCreate(
        user_id=current_user.id, 
        transaction_uuid=esewa_data.transaction_uuid,
        total_amount=esewa_data.total_amount,
        status="success", 
        transaction_code=esewa_data.transaction_code,
    )

    result = await payments_collection.insert_one(payment_record.model_dump(exclude_none=True))

    if not result.inserted_id:
         raise HTTPException(status_code=500, detail="Failed to record payment details.")

    update_result = await users_collection.update_one(
        {"_id": ObjectId(current_user.id)},
        {"$set": {"has_paid": True}}
    )

    if update_result.modified_count == 0 and update_result.matched_count == 1:
       pass
    elif update_result.matched_count == 0:
         raise HTTPException(status_code=500, detail="Failed to update user payment status.")

    return {
        "message": "Payment recorded successfully",
        "payment_id": str(result.inserted_id),
        "user_id": current_user.id,
        "has_paid": True 
    }

class PaymentRecordResponse(BaseModel):
    id: str = Field(alias='_id')
    user_id: str
    user_name: str = "Unknown User"
    transaction_uuid: str
    total_amount: float
    status: str
    transaction_code: str
    paid_at: datetime 
    model_config = {
        "populate_by_name": True,
        "json_encoders": {ObjectId: str} 
    }

@app.get("/payments/history", response_model=List[PaymentRecordResponse],dependencies=[Depends(get_current_admin)])
async def get_payment_history(
    current_user: User = Depends(get_current_user_from_cookie) 
):
    """
    Retrieves the payment history for the currently logged-in user,
    sorted by most recent first.
    """
    user_id = current_user.id 
    payments_cursor = payments_collection.find(
        {"user_id": user_id}
    ).sort("paid_at", -1)

    payment_history = []
    async for payment_doc in payments_cursor:
        try:
            payment_data = PaymentRecordResponse(**payment_doc)
            payment_history.append(payment_data)
        except Exception as e:
             print(f"Error parsing payment document: {e}")
             print(f"Problematic document: {payment_doc}")

    if not payment_history:
        pass

    return payment_history

@app.get("/admin/payments/history", response_model=List[PaymentRecordResponse], dependencies=[Depends(get_current_admin)])
async def get_all_payment_history():
    """
    Retrieves the payment history for ALL users, including user names.
    Requires administrator privileges.
    Sorted by most recent first.
    """
    print("Admin fetching all payment history...")

    pipeline = [
        {
            "$addFields": {
                "user_object_id": {
                    "$convert": {
                        "input": "$user_id",
                        "to": "objectId",
                        "onError": None,
                        "onNull": None
                    }
                }
            }
        },
        {
            "$lookup": {
                "from": "users",        
                "localField": "user_object_id",
                "foreignField": "_id",
                "as": "user_details"
            }
        },
        {
            "$unwind": {
                "path": "$user_details",
                "preserveNullAndEmptyArrays": True
            }
        },
        {
            "$project": {
                "_id": 1,
                "user_id": 1,
                "transaction_uuid": 1,
                "total_amount": 1,
                "status": 1,
                "transaction_code": 1,
                "paid_at": 1,
                "user_name": {         
                    "$ifNull": ["$user_details.username", "Unknown User"] 
                }
            }
        },
        {
            "$sort": { "paid_at": -1 }
        }
    ]
    payments_cursor = payments_collection.aggregate(pipeline)

    all_payment_history = []
    async for payment_doc in payments_cursor:
        try:
            payment_data_dict = dict(payment_doc)
            if '_id' in payment_data_dict:
                 payment_data_dict['_id'] = str(payment_data_dict['_id'])

            payment_data = PaymentRecordResponse(**payment_data_dict)
            all_payment_history.append(payment_data)

        except Exception as e:
             print(f"Error processing payment document for admin view: {e}")
             print(f"Problematic document (after _id conversion): {payment_data_dict if 'payment_data_dict' in locals() else payment_doc}")
             continue

    print(f"Admin found {len(all_payment_history)} total payment records.")

    return all_payment_history
@app.post("/exam-notices", response_model=ExamNotice, status_code=201,dependencies=[Depends(get_current_admin)])
async def create_exam_notice(
    notice: ExamNoticeBase,
):
    """
    Create a new exam notice. Only accessible by admins.
    """
    notice_data = notice.model_dump()
    now = datetime.now(timezone.utc)
    notice_data["created_at"] = now
    notice_data["updated_at"] = now

    insert_result = await exam_notices_collection.insert_one(notice_data)
    created_notice = await exam_notices_collection.find_one({"_id": insert_result.inserted_id})

    if not created_notice:
        raise HTTPException(status_code=500, detail="Failed to create exam notice")

    created_notice["_id"] = str(created_notice["_id"])
    return ExamNotice.model_validate(created_notice).model_dump(by_alias=True)

@app.get("/exam-notices", response_model=List[ExamNotice])
async def get_all_exam_notices():
    """
    Get all exam notices. Accessible by anyone (logged in or not).
    Sorted by schedule date, descending (most recent first).
    """
    notices = await exam_notices_collection.find().sort("schedule", -1).to_list(None) 
    return [ExamNotice.model_validate({**n, "_id": str(n["_id"])}) for n in notices]


@app.get("/exam-notices/{notice_id}", response_model=ExamNotice)
async def get_exam_notice(notice_id: str):
    """
    Get a specific exam notice by its ID. Accessible by anyone.
    """
    try:
        obj_id = ObjectId(notice_id)
    except InvalidId:
        raise HTTPException(status_code=400, detail="Invalid notice ID format")

    notice = await exam_notices_collection.find_one({"_id": obj_id})
    if notice is None:
        raise HTTPException(status_code=404, detail="Exam notice not found")

    notice["_id"] = str(notice["_id"]) 
    return ExamNotice.model_validate(notice)

@app.put("/exam-notices/{notice_id}", response_model=ExamNotice,dependencies=[Depends(get_current_admin)])
async def update_exam_notice(
    notice_id: str,
    notice_update: ExamNoticeBase,
):
    """
    Update an existing exam notice. Only accessible by admins.
    """
    try:
        obj_id = ObjectId(notice_id)
    except InvalidId:
        raise HTTPException(status_code=400, detail="Invalid notice ID format")

    existing_notice = await exam_notices_collection.find_one({"_id": obj_id})
    if existing_notice is None:
        raise HTTPException(status_code=404, detail="Exam notice not found")

    update_data = notice_update.model_dump(exclude_unset=True) 
    update_data["updated_at"] = datetime.now(timezone.utc)

    result = await exam_notices_collection.update_one(
        {"_id": obj_id},
        {"$set": update_data}
    )

    if result.modified_count == 0 and not update_data:
         existing_notice["_id"] = str(existing_notice["_id"])
         return ExamNotice.model_validate(existing_notice)
    elif result.modified_count == 0 and update_data:
        updated_notice = await exam_notices_collection.find_one({"_id": obj_id})
        if updated_notice:
            updated_notice["_id"] = str(updated_notice["_id"])
            return ExamNotice.model_validate(updated_notice)
        else: 
             raise HTTPException(status_code=404, detail="Exam notice not found after update attempt")


    updated_notice = await exam_notices_collection.find_one({"_id": obj_id})
    if updated_notice is None: # Should not happen, but check
        raise HTTPException(status_code=404, detail="Exam notice not found after update")

    updated_notice["_id"] = str(updated_notice["_id"]) # Convert _id
    return ExamNotice.model_validate(updated_notice)


@app.delete("/exam-notices/{notice_id}", status_code=204, dependencies=[Depends(get_current_admin)])
async def delete_exam_notice(
    notice_id: str,
):
    """
    Delete an exam notice. Only accessible by admins. Returns No Content on success.
    """
    try:
        obj_id = ObjectId(notice_id)
    except InvalidId:
        raise HTTPException(status_code=400, detail="Invalid notice ID format")

    delete_result = await exam_notices_collection.delete_one({"_id": obj_id})

    if delete_result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Exam notice not found")

    return None 

@app.post("/upload", dependencies=[Depends(get_current_admin)]) # Secured endpoint
async def upload_content(
    request: Request, # To read dynamic form data
    field: str = Form(...), # Field name is required
):
    print(f"Upload requested for field: {field}")

    if not os.path.exists(UPLOAD_DIR):
        os.makedirs(UPLOAD_DIR, exist_ok=True)

    field_safe = re.sub(r'[^\w_.-]', '_', field)
    field_upload_dir = os.path.join(UPLOAD_DIR, field_safe)
    os.makedirs(field_upload_dir, exist_ok=True)

    # Dictionary to store saved file paths, structured as required by fields_collection
    field_data_paths = {"field": field, "subjects": {}, "overall_sample_questions": None}

    async def save_and_index(upload_file: UploadFile, base_dir: str, subject: str, source_type: str) -> Optional[str]:
        """Saves a single uploaded file and triggers its indexing."""
        if not upload_file or not upload_file.filename:
            print(f"Warning: Received empty or invalid file for subject '{subject}', type '{source_type}'.")
            return None

        filename = os.path.basename(upload_file.filename)
        if not filename:
             print(f"Warning: Received file with no filename for subject '{subject}', type '{source_type}'.")
             return None # Should not happen with UploadFile but defensive

        # Create subject-specific directory inside the field dir
        subject_safe = re.sub(r'[^\w_.-]', '_', subject) # Sanitize subject name
        sub_dir = os.path.join(base_dir, subject_safe)
        os.makedirs(sub_dir, exist_ok=True)

        file_path = os.path.join(sub_dir, filename)

        # Use aiofiles for writing to prevent blocking the event loop
        try:
            async with aiofiles.open(file_path, "wb") as out_file:
                # Read file in chunks asynchronously
                while content := await upload_file.read(1024 * 1024): # Read in 1MB chunks
                    await out_file.write(content)
            print(f"File saved: {file_path}")

            # Trigger the indexing process for the saved file
            await index_pdf_content(file_path, field, subject, source_type)

            return file_path # Return the path where the file was saved
        except Exception as e:
            print(f"ERROR saving or indexing file '{filename}' for '{subject}': {e}")
            traceback.print_exc() # Print traceback for file errors
            return None # Return None if saving or indexing failed


    # --- Process uploaded files from the form ---
    form = await request.form()

    # Process dynamic subject book files (e.g., physics_books, english_books, biology_books)
    # Assumes subject books form fields end with '_books'
    subject_book_keys = [key for key in form.keys() if key.endswith("_books")]

    for key in subject_book_keys:
        files: List[UploadFile] = form.getlist(key) # Use getlist for multiple files
        if files:
            # Derive subject name from the key (e.g., 'physics_books' -> 'Physics')
            # Handle potential empty string after stripping/replacing
            subject_name_raw = key[:-6].replace("_", " ").strip()
            if not subject_name_raw:
                 print(f"Warning: Skipping form key '{key}' as subject name is empty.")
                 continue
            subject_name = subject_name_raw.title() # Capitalize words


            print(f"Processing files for dynamic subject: {subject_name}")
            field_data_paths["subjects"].setdefault(subject_name, {"books": []}) # Ensure subject entry exists

            for file in files:
                saved_path = await save_and_index(file, field_upload_dir, subject_name, "book")
                if saved_path:
                    field_data_paths["subjects"][subject_name]["books"].append(saved_path)
                else:
                    # Handle failure to save/index a specific file
                    print(f"Failed to save/index file: {file.filename} for subject {subject_name}")


    # Process the overall sample questions file (assuming key is 'overall_sample_questions')
    overall_sample_questions_file: Optional[UploadFile] = form.get('overall_sample_questions') # Use get for single file
    if overall_sample_questions_file and overall_sample_questions_file.filename:
         print(f"Processing overall sample questions file: {overall_sample_questions_file.filename}")
         # Use a distinct directory like 'samples' inside the field directory
         samples_dir_base = os.path.join(field_upload_dir, "samples")
         os.makedirs(samples_dir_base, exist_ok=True) # Ensure directory exists

         # Subject for overall samples is hardcoded as 'overall' for consistency with generation logic
         saved_path = await save_and_index(overall_sample_questions_file, samples_dir_base, "overall", "sample")
         if saved_path:
             field_data_paths["overall_sample_questions"] = saved_path
         else:
             print(f"Failed to save/index overall sample questions file: {overall_sample_questions_file.filename}")


    # --- Update field configuration in MongoDB ---
    try:
        update_result = await fields_collection.update_one(
            {"field": field},
            {"$set": field_data_paths},
            upsert=True
        )
        print(f"MongoDB upsert result for field '{field}': {update_result.raw_result}")

    except Exception as e:
        print(f"ERROR saving field metadata to MongoDB for '{field}': {e}")
        traceback.print_exc() # Print traceback for DB errors


    return {"message": f"Content upload and indexing initiated for field: {field}"}


@app.get("/fields")
async def get_fields():
    """Get list of fields available for creating tests."""
    fields_cursor = fields_collection.find({}, {"_id": 0, "field": 1})
    fields = await fields_cursor.to_list(length=None)
    return [f.get("field") for f in fields if f.get("field")]

@app.post("/generate_questions_for_review/{field}", response_model=List[QuestionModel],dependencies=[Depends(get_current_admin)])
async def generate_questions_for_review(
    field: str,
):
    """Generates questions for a field but DOES NOT save them."""
    print(f"Question generation requested for field: {field} (WARNING: Unauthenticated)")
    field_data = await fields_collection.find_one({"field": field})
    if not field_data:
        raise HTTPException(status_code=404, detail=f"Config for field '{field}' not found.")

    subjects = list(field_data.get("subjects", {}).keys())
    num_subjects = len(subjects) 

    total_questions_request = 100
    target_percentages = { "sample": 30, "books": 60, "ai": 10 }

    if num_subjects == 0:
        return []

    base_questions_per_subject = total_questions_request // num_subjects
    remainder_questions = total_questions_request % num_subjects
    questions_allocation = {}
    for i, subject in enumerate(subjects):
        questions_allocation[subject] = base_questions_per_subject + (1 if i < remainder_questions else 0)

    all_generated_question_models: List[QuestionModel] = []
    # Use a reasonable timeout for the HTTP client call
    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=60.0)) as client:
        for subject in subjects:
            num_questions_request_subject = questions_allocation[subject]
            if num_questions_request_subject <= 0:
                 print(f"Skipping {subject}: Allocated 0 questions.")
                 continue

            print(f"\n--- Preparing generation payload for {subject} ({num_questions_request_subject} questions) ---")

            subject_data = field_data.get("subjects", {}).get(subject, {})
            # Pass only filenames, not full paths, to the question generation service
            subject_book_filenames = [os.path.basename(p) for p in subject_data.get("books", [])]
            sample_pdf_filename = os.path.basename(field_data["overall_sample_questions"]) if field_data.get("overall_sample_questions") else None

            if not subject_book_filenames and not sample_pdf_filename and target_percentages['ai'] == 0:
                print(f"Skipping {subject}: No sources and AI percentage is 0.")
                continue

            # Pass the upload directory path so QGen service can access the files
            source_file_paths = []
            if sample_pdf_filename and field_data.get("overall_sample_questions"):
                 source_file_paths.append(field_data["overall_sample_questions"])
            if subject_book_filenames:
                 subj_dir = os.path.join(UPLOAD_DIR, re.sub(r'[^\w_.-]', '_', field), subject)
                 source_file_paths.extend([os.path.join(subj_dir, fname) for fname in subject_book_filenames])

            payload = {
                "field": field,
                "subject": subject,
                "num_questions_request": num_questions_request_subject,
                "target_percentages": target_percentages,
                "source_file_paths": source_file_paths, # Pass list of file paths
                "qdrant_collection_name": QDRANT_COLLECTION_NAME, # Pass collection name
                "embedding_model_name": EMBEDDING_MODEL_NAME, # Pass embedding model name
                # Add other necessary config for QGen service like Qdrant URL if not using shared client
            }

            try:
                print(f"Calling generation service for {subject} with payload: {payload}")
                response = await client.post(
                    f"{QUESTION_GENERATION_URL}/generate_questions_rag",
                    json=payload,
                )
                response.raise_for_status() # Raise HTTPError for bad responses (4xx or 5xx)
                subject_questions_strings: List[str] = response.json()

                print(f"Received {len(subject_questions_strings)} question strings for {subject}.")
                for q_str in subject_questions_strings:
                    parsed_model = parse_generated_question_string(q_str, field, subject, source="ai") # Default source
                    if parsed_model:
                        all_generated_question_models.append(parsed_model)

            except httpx.HTTPStatusError as e:
                error_body = await e.response.text() if hasattr(e.response, 'text') else "<no response body>"
                print(f"HTTP Error calling QGen service for {subject}: Status {e.response.status_code}, Response: {error_body}")
            except httpx.RequestError as e:
                print(f"Request Error calling QGen service for {subject}: {type(e).__name__}: {e}")
            except Exception as e:
                print(f"Error processing generation response for {subject}: {type(e).__name__}: {e}")


    print(f"\n--- Finalizing Generation for Review ---")
    print(f"Total parsed questions before dedupe: {len(all_generated_question_models)}")

    # Deduplicate based on question text (case-insensitive, whitespace-agnostic)
    seen_texts = set()
    unique_questions: List[QuestionModel] = []
    for q_model in all_generated_question_models:
        # Normalize text: lowercase, remove leading/trailing whitespace, collapse multiple spaces
        norm_text = ' '.join(q_model.question_text.lower().split()).strip()
        if norm_text and norm_text not in seen_texts: # Check if not empty after normalization
            unique_questions.append(q_model)
            seen_texts.add(norm_text)
        else:
             print(f"Skipping potential duplicate or empty question: {q_model.question_text[:50]}...")


    print(f"Total unique questions generated for review: {len(unique_questions)}")
    return unique_questions

# --- Question Parsing Helper (Adjusted) ---
def parse_generated_question_string(q_string: str, field: str, subject: str, source: str = "ai") -> Optional[QuestionModel]:
    """
    Parses a raw string from the question generation service into a QuestionModel.
    Assumes the format:
    Question: The question text?
    A) Option A
    B) Option B
    C) Option C
    D) Option D
    Answer: A
    """
    try:
        lines = [line.strip() for line in q_string.split('\n') if line.strip()]
        if not lines:
            print(f"Warning: Skipping question due to empty string.")
            return None

        q_text = None
        options_data: List[QuestionOption] = []
        correct_answer_char = None

        current_state = "question" 

        for line in lines:
            if current_state == "question":
                if line.lower().startswith("question:"):
                    q_text = line[len("question:"):].strip()
                    current_state = "options"
            elif current_state == "options":
                # Match option lines like "A) Option text"
                option_match = re.match(r'^([A-D])\)\s*(.*)$', line, re.IGNORECASE)
                if option_match:
                    option_char = option_match.group(1).upper()
                    option_text = option_match.group(2).strip()
                    # Ensure options are added in order A, B, C, D
                    if option_char == chr(ord('A') + len(options_data)):
                         options_data.append(QuestionOption(text=option_text))
                         if len(options_data) == 4:
                             current_state = "answer" # Expecting answer next
                    else:
                         print(f"Warning: Options out of expected order or missing for question starting: {q_text[:50] if q_text else 'N/A'}... Line: {line}")
                elif line.lower().startswith("answer:"):
                     # If we jump directly to answer after fewer than 4 options, it's likely malformed
                     print(f"Warning: Found 'Answer:' before 4 options for question starting: {q_text[:50] if q_text else 'N/A'}... Line: {line}")
                     correct_answer_char = line[len("answer:"):].strip().upper()
                     current_state = "done" # Finished parsing
                     break # Exit loop early

            elif current_state == "answer":
                if line.lower().startswith("answer:"):
                    correct_answer_char = line[len("answer:"):].strip().upper()
                    current_state = "done" # Finished parsing
                    break # Exit loop early

            if current_state == "done":
                break # Exit loop once answer is found

        # --- Validation after parsing ---
        if not q_text:
            print(f"Warning: Skipping question due to missing 'Question:' text: {q_string[:50]}...")
            return None
        if len(options_data) != 4:
             print(f"Warning: Skipping question '{q_text[:50] if q_text else 'N/A'}...' due to incorrect number of options ({len(options_data)}).")
             return None
        if not correct_answer_char:
             print(f"Warning: Skipping question '{q_text[:50] if q_text else 'N/A'}...' due to missing 'Answer:'.")
             return None

        # Find the correct option ID based on the correct answer character (A, B, C, D)
        correct_option_id = None
        option_index = ord(correct_answer_char) - ord('A')
        if 0 <= option_index < len(options_data):
            correct_option_id = options_data[option_index].id
        else:
            print(f"Warning: Skipping question '{q_text[:50] if q_text else 'N/A'}...' due to invalid correct answer character '{correct_answer_char}'.")
            return None

        return QuestionModel(
            question_text=q_text,
            options=options_data,
            correct_option_id=correct_option_id,
            field=field,
            subject=subject,
            source=source # Source might need to come from QGen service response
        )
    except Exception as e:
        print(f"FATAL Error parsing question string: {e}\nString: {q_string}")
        return None

@app.post("/question_sets", response_model=Dict[str, str], dependencies=[Depends(get_current_admin)])
async def save_question_set(
    request: SaveQuestionsRequest,
):
    """Saves a finalized set of questions provided by the frontend."""
    print(f"Question set save requested for field: {request.field} (WARNING: Unauthenticated)")
    if not request.questions:
        raise HTTPException(status_code=400, detail="Cannot save an empty question set.")
    validated_questions = []
    for q_data in request.questions:
        try:
            q_dict = q_data.model_dump() if isinstance(q_data, BaseModel) else q_data
            validated_q = QuestionModel(**q_dict)
            if validated_q.correct_option_id not in [opt.id for opt in validated_q.options]:
                 print(f"Warning: Correct option ID {validated_q.correct_option_id} not found in options for question {validated_q.id}. Skipping this question.")
                 continue 
            validated_questions.append(validated_q.model_dump()) # Convert back to dict for saving
        except ValidationError as e:
            print(f"Validation error for a question: {e}. Skipping this question.")
        except Exception as e:
             print(f"Unexpected error validating question: {e}. Skipping this question.")


    if not validated_questions:
         raise HTTPException(status_code=400, detail="No valid questions found to save after validation.")

    question_set_data = {
        "field": request.field,
        "questions": validated_questions,
        "created_at": datetime.now(timezone.utc)
    }

    insert_result = await question_sets_collection.insert_one(question_set_data)
    question_set_id = str(insert_result.inserted_id)

    print(f"Question set for field '{request.field}' saved with ID: {question_set_id}")
    return {"question_set_id": question_set_id}

@app.get("/test_questions/{field}")
async def get_test_questions(
    field: str,
):
    """
    Fetches the latest saved question set for a given field,
    bypassing strict validation during load but filtering malformed questions.
    WARNING: Bypassing strict validation can hide data issues.
    """
    print(f"Test questions requested for field: {field} (WARNING: Unauthenticated)")

    latest_set_cursor = question_sets_collection.find(
        {"field": field}
    ).sort("created_at", -1).limit(1)

    latest_set_data = await latest_set_cursor.to_list(length=1)

    if not latest_set_data:
        raise HTTPException(status_code=404, detail=f"No saved question sets found for field '{field}'. Generate and save questions first.")

    # Get the raw data dictionary from the database
    question_set_data = latest_set_data[0]
    question_set_id_from_db = str(question_set_data.get('_id', 'N/A')) # Get the original MongoDB _id
    question_set_field = question_set_data.get('field', field) # Get field from data, fallback to URL param
    question_set_created_at = question_set_data.get('created_at', None) 
    # --- NEW: Get duration_minutes from the database data ---
    question_set_duration_minutes = question_set_data.get('duration_minutes', 120) # Use saved duration, fallback to 120
    if not isinstance(question_set_duration_minutes, int) or question_set_duration_minutes <= 0:
         print(f"Warning: Invalid or missing 'duration_minutes' in set {question_set_id_from_db}. Falling back to default 120 minutes.")
         question_set_duration_minutes = 120

    raw_questions = question_set_data.get('questions', [])

    if not isinstance(raw_questions, list):
        print(f"Error: 'questions' field in set {question_set_id_from_db} is not a list.")
        raise HTTPException(status_code=500, detail=f"Corrupted data: Question set {question_set_id_from_db} has invalid questions format.")


    print(f"Processing question set {question_set_id_from_db} with {len(raw_questions)} raw questions.")

    questions_for_student = []
    for i, raw_q in enumerate(raw_questions):

          if not isinstance(raw_q, dict):
              print(f"Warning: Item at index {i} in questions array of set {question_set_id_from_db} is not a dictionary. Skipping.")
              continue

          q_id = raw_q.get('id') or raw_q.get('_id') 
          q_text = raw_q.get('question_text')
          q_options = raw_q.get('options')
          q_correct_option_id = raw_q.get('correct_option_id')
          q_field = raw_q.get('field')
          q_subject = raw_q.get('subject') 
          q_source = raw_q.get('source')

          if not q_id or not isinstance(q_id, str):
              print(f"Warning: Skipping question at index {i} in set {question_set_id_from_db}: Missing or invalid 'id'. Raw data: {raw_q}")
              continue
          if not q_text or not isinstance(q_text, str):
              print(f"Warning: Skipping question {q_id} in set {question_set_id_from_db}: Missing or invalid 'question_text'. Raw data: {raw_q}")
              continue
          if not isinstance(q_options, list) or len(q_options) != 4:
               print(f"Warning: Skipping question {q_id} in set {question_set_id_from_db}: Invalid 'options' format or count ({len(q_options) if isinstance(q_options, list) else 'N/A'}). Raw data: {raw_q}")
               continue
          if not q_correct_option_id or not isinstance(q_correct_option_id, str):
               print(f"Warning: Skipping question {q_id} in set {question_set_id_from_db}: Missing or invalid 'correct_option_id'. This question is malformed. Raw data: {raw_q}")
               continue

          valid_options = True
          processed_options = []
          for opt_i, raw_opt in enumerate(q_options):
               if not isinstance(raw_opt, dict) or not raw_opt.get('id') or not raw_opt.get('text'):
                  print(f"Warning: Invalid option format for option {opt_i} in question {q_id}. Skipping this question.")
                  valid_options = False
                  break
               processed_options.append({
                   'id': str(raw_opt['id']), 
                   'text': str(raw_opt['text']),
               })

          if not valid_options:
               continue 

          if q_correct_option_id not in [opt['id'] for opt in processed_options]:
               print(f"Warning: Correct option ID '{q_correct_option_id}' for question {q_id} does not match any option ID. Skipping this question as malformed.")
               continue

          question_for_student = {
               'id': str(q_id), 
               'question_text': str(q_text), 
               'options': processed_options, 
               'field': str(q_field if q_field is not None else question_set_field), 
               'subject': str(q_subject) if q_subject is not None else 'unknown', 
               'source': str(q_source) if q_source is not None else 'unknown', 
           }
          questions_for_student.append(question_for_student)

    if not questions_for_student:
          raise HTTPException(status_code=404, detail=f"Latest question set ({question_set_id_from_db}) for field '{field}' was found, but contained no valid questions after processing.")

    response_data = {
        'id': question_set_id_from_db, 
        'field': question_set_field,
        'questions': questions_for_student, 
        'created_at': question_set_created_at,
        'duration_minutes': question_set_duration_minutes 
    }
 
    return response_data

cycling_state_collection: AsyncIOMotorCollection = db["cycling_state"]
@app.get("/test_questions_student/{field}") 
async def get_test_questions(
    field: str,
):
    """
    Fetches question sets for a given field, cycling through them based on creation date.
    Avoids repeating sets until all available sets for the field have been served.
    Filters malformed questions from the selected set.
    EXCLUDES the *latest* uploaded question set for the given field from the cycling pool.
    WARNING: Bypassing strict validation can hide data issues.
    This cycling is global per field, not per user (due to lack of authentication).
    If no sets are found or if the selected set contains no valid questions after filtering, returns a message.
    """
    all_sets_cursor = question_sets_collection.find(
        {"field": field}
    ).sort("created_at", 1)

    all_sets_list = await all_sets_cursor.to_list(length=None) 

    if not all_sets_list:
        return {"message": f"No saved question sets found for field '{field}'. Generate and save questions first."}

    latest_set = all_sets_list[-1]
    sets_to_cycle = all_sets_list[:-1] 

    if not sets_to_cycle:
        return {"message": f"Only the latest question set is available for field '{field}', which cannot be served according to the rules. No other sets are available for cycling."}

    set_ids_to_cycle = [str(s['_id']) for s in sets_to_cycle]

    cycling_state = await cycling_state_collection.find_one({"field": field})

    last_served_set_id = None
    if cycling_state:
        last_served_set_id = cycling_state.get("last_served_set_id")

    next_set_index = 0 

    if last_served_set_id:
        try:
            last_index = set_ids_to_cycle.index(last_served_set_id)
            next_set_index = (last_index + 1) % len(set_ids_to_cycle)

        except ValueError:
            print(f"Warning: Last served set ID '{last_served_set_id}' not found in current cycling sets for field '{field}'. Resetting cycle to the first available non-latest set.")
            next_set_index = 0 

    question_set_data = sets_to_cycle[next_set_index]
    question_set_id_from_db = str(question_set_data.get('_id', 'N/A')) 
    next_set_id_to_store = question_set_id_from_db

    await cycling_state_collection.find_one_and_update(
        {"field": field},
        {"$set": {"last_served_set_id": next_set_id_to_store, "updated_at": datetime.now(timezone.utc)}},
        upsert=True
    )

    print(f"Serving set ID: {question_set_id_from_db} for field: {field}. This set was selected from the non-latest sets. State updated to serve from this set next time.")

    question_set_field = question_set_data.get('field', field)
    question_set_created_at = question_set_data.get('created_at', None)

    raw_questions = question_set_data.get('questions', [])

    if not isinstance(raw_questions, list):
        print(f"Error: 'questions' field in set {question_set_id_from_db} is not a list.")
 
        return {"message": f"Selected question set ({question_set_id_from_db}) for field '{field}' has an invalid questions format."}


    print(f"Processing question set {question_set_id_from_db} with {len(raw_questions)} raw questions.")

    questions_for_student = []
    for i, raw_q in enumerate(raw_questions):
          if not isinstance(raw_q, dict):
              print(f"Warning: Item at index {i} in questions array of set {question_set_id_from_db} is not a dictionary. Skipping.")
              continue

          q_id = raw_q.get('id') or raw_q.get('_id') 
          q_text = raw_q.get('question_text')
          q_options = raw_q.get('options')
          q_correct_option_id = raw_q.get('correct_option_id') 
          q_field = raw_q.get('field') 
          q_subject = raw_q.get('subject') 
          q_source = raw_q.get('source')

          if not q_id or not isinstance(q_id, str):
              print(f"Warning: Skipping question at index {i} in set {question_set_id_from_db}: Missing or invalid 'id'. Raw data: {raw_q}")
              continue
          if not q_text or not isinstance(q_text, str):
              print(f"Warning: Skipping question {q_id} in set {question_set_id_from_db}: Missing or invalid 'question_text'. Raw data: {raw_q}")
              continue
          if not isinstance(q_options, list) or len(q_options) != 4:
               print(f"Warning: Skipping question {q_id} in set {question_set_id_from_db}: Invalid 'options' format or count ({len(q_options) if isinstance(q_options, list) else 'N/A'}). Raw data: {raw_q}")
               continue
          if not q_correct_option_id or not isinstance(q_correct_option_id, str):
               print(f"Warning: Skipping question {q_id} in set {question_set_id_from_db}: Missing or invalid 'correct_option_id'. This question is malformed. Raw data: {raw_q}")
               continue

          valid_options = True
          processed_options = []
          for opt_i, raw_opt in enumerate(q_options):
               if not isinstance(raw_opt, dict) or not raw_opt.get('id') or not raw_opt.get('text'):
                    print(f"Warning: Invalid option format for option {opt_i} in question {q_id}. Skipping this question.")
                    valid_options = False
                    break
               processed_options.append({
                    'id': str(raw_opt['id']), 
                    'text': str(raw_opt['text']), 
               })

          if not valid_options:
               continue 

          if q_correct_option_id not in [opt['id'] for opt in processed_options]:
               print(f"Warning: Correct option ID '{q_correct_option_id}' for question {q_id} does not match any option ID. Skipping this question as malformed.")
               continue

          question_for_student = {
               'id': str(q_id), 
               'question_text': str(q_text), 
               'options': processed_options, 
               'field': str(q_field if q_field is not None else question_set_field), 
               'subject': str(q_subject) if q_subject is not None else 'unknown', 
               'source': str(q_source) if q_source is not None else 'unknown',
           }
          questions_for_student.append(question_for_student)

    if not questions_for_student:
          return {"message": f"Selected question set ({question_set_id_from_db}) for field '{field}' was found, but contained no valid questions after processing."}
    response_data = {
        'id': question_set_id_from_db, 
        'field': question_set_field,
        'questions': questions_for_student, 
        'created_at': question_set_created_at,
    }

    return response_data

@app.post("/submit_test")
async def submit_test(
    payload: TestSubmission,
):
    """Receives student's answers, scores the test, and saves the result."""

    test_id_str = payload.test_id
    student_id = payload.student_id
    student_name = payload.student_name
    student_answers = payload.answers 

    if not test_id_str or not student_id or not student_name or not student_answers:
        raise HTTPException(status_code=400, detail="Missing test_id, student_id, student_name, or answers.")
    try:
        obj_test_id =ObjectId(test_id_str)
    except InvalidId:
        raise HTTPException(status_code=400, detail=f"invalid test Id format:{test_id_str}")
    except Exception as e:
        raise HTTPException(status_code=500, detail="Error Processing test ID.")
    question_set_data = await question_sets_collection.find_one({"_id": obj_test_id})

    if not question_set_data:
        raise HTTPException(status_code=404, detail=f"Question set with ID '{test_id_str}' not found.")

    try:
        if '_id' in question_set_data and isinstance(question_set_data['_id'], ObjectId):
            question_set_data['_id'] = str(question_set_data['_id'])
         
        question_set = QuestionSet(**question_set_data)
    except Exception as e:
         raise HTTPException(status_code=500, detail=f"Error processing question set data.")

    score = 0
    total_questions = len(question_set.questions)

    correct_answers_map = {q.id: q.correct_option_id for q in question_set.questions}

    for question_id, submitted_option_id in student_answers.items():
        if question_id in correct_answers_map:
            if submitted_option_id == correct_answers_map[question_id]:
                score += 1
        else:
            pass

    test_result_data = TestResult(
        student_id=student_id, 
        student_name=student_name, 
        question_set_id=test_id_str,
        answers=student_answers, 
        score=score,
        total_questions=total_questions,
        submission_time=datetime.now(timezone.utc)
    ).model_dump(by_alias=True, exclude_unset=True) 

    try:
        insert_result = await test_results_collection.insert_one(test_result_data)
        result_id = str(insert_result.inserted_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to save test result.")

    return {
        "message": "Test submission received and scored.",
        "test_result_id": result_id,
        "score": score,
        "total_questions": total_questions
    }

@app.post("/submit_test_seperate")
async def submit_test(
    payload: TestSubmission,
):
    """Receives student's answers, scores the test, and saves the result."""

    test_id_str = payload.test_id
    student_id = payload.student_id
    student_name = payload.student_name
    student_answers = payload.answers 

    if not test_id_str or not student_id or not student_name or not student_answers:
        raise HTTPException(status_code=400, detail="Missing test_id, student_id, student_name, or answers.")
    try:
        obj_test_id =ObjectId(test_id_str)
    except InvalidId:
        raise HTTPException(status_code=400, detail=f"invalid test Id format:{test_id_str}")
    except Exception as e:
        raise HTTPException(status_code=500, detail="Error Processing test ID.")
    question_set_data = await question_sets_collection.find_one({"_id": obj_test_id})

    if not question_set_data:
        raise HTTPException(status_code=404, detail=f"Question set with ID '{test_id_str}' not found.")

    try:
        if '_id' in question_set_data and isinstance(question_set_data['_id'], ObjectId):
            question_set_data['_id'] = str(question_set_data['_id'])
         
        question_set = QuestionSet(**question_set_data)
    except Exception as e:
         raise HTTPException(status_code=500, detail=f"Error processing question set data.")

    score = 0
    total_questions = len(question_set.questions)

    correct_answers_map = {q.id: q.correct_option_id for q in question_set.questions}

    for question_id, submitted_option_id in student_answers.items():
        if question_id in correct_answers_map:
            if submitted_option_id == correct_answers_map[question_id]:
                score += 1
        else:
            pass

    test_result_data = TestResult(
        student_id=student_id, 
        student_name=student_name, 
        question_set_id=test_id_str,
        answers=student_answers, 
        score=score,
        total_questions=total_questions,
        submission_time=datetime.now(timezone.utc)
    ).model_dump(by_alias=True, exclude_unset=True) 

    try:
        insert_result = await test_results_collection1.insert_one(test_result_data)
        result_id = str(insert_result.inserted_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to save test result.")

    return {
        "message": "Test submission received and scored.",
        "test_result_id": result_id,
        "score": score,
        "total_questions": total_questions
    }

@app.get("/results/me", response_model=List[TestResult])
async def get_my_results(
    student_id: str
):
    results_cursor = test_results_collection.find({"student_id": student_id}).sort("submission_time", -1)
    results_data = await results_cursor.to_list(length=None)

    formatted_results = []
    for result in results_data:
         if '_id' in result:
             result['id'] = str(result['_id'])
             del result['_id']
         formatted_results.append(TestResult(**result)) # Validate and format using Pydantic

    return formatted_results

@app.get("/results/test/{test_id}", response_model=List[TestResult])
async def get_results_by_test(
    test_id: str,
):
    results_cursor = test_results_collection.find({"question_set_id": test_id}).sort("submission_time", 1)
    results_data = await results_cursor.to_list(length=None)
    formatted_results = []
    for result in results_data:
         if '_id' in result:
             result['id'] = str(result['_id'])
             del result['_id']
         formatted_results.append(TestResult(**result)) 

    return formatted_results

@app.get("/results", response_model=List[TestResult])
async def get_all_results():
    results_cursor = test_results_collection.find({}).sort("submission_time", -1)
    results_data = await results_cursor.to_list(length=None)
    formatted_results = []
    for result in results_data:
         if '_id' in result:
             result['id'] = str(result['_id'])
             del result['_id']
         formatted_results.append(TestResult(**result)) 

    return formatted_results

@app.get("/results/test/{test_id}/students", response_model=List[TestResult])
async def get_results_by_test_sorted_by_student(
    test_id: str,
):
    results_cursor = test_results_collection.find({"question_set_id": test_id}).sort("student_name", 1)
    results_data = await results_cursor.to_list(length=None)
    formatted_results = []
    for result in results_data:
        if '_id' in result:
            result['id'] = str(result['_id'])
            del result['_id']
        formatted_results.append(TestResult(**result))

    return formatted_results

@app.get("/results/tests", response_model=List[str])
async def get_all_test_ids():
    test_ids = await test_results_collection.distinct("question_set_id")
    return test_ids

class Option(BaseModel):
    id: str = Field(..., description="Unique identifier for the option")
    text: str = Field(..., description="The text content of the option")

class QuestionAnalysis(BaseModel):
    question_id: str
    question_text: str
    options: List[Option]
    student_answer_id: Optional[str] 
    student_answer_text: Optional[str]
    correct_answer_id: str
    correct_answer_text: str
    is_correct: bool
    explanation: Optional[str] = None 

class TestResultAnalysis(BaseModel):
    test_result_id: str
    student_id: str
    student_name: str
    question_set_id: str
    score: int
    total_questions: int
    submission_time: datetime
    questions_analysis: List[QuestionAnalysis]

MAX_CONCURRENT_LLM_CALLS = 15 
llm_semaphore = asyncio.Semaphore(MAX_CONCURRENT_LLM_CALLS)
@retry(wait=wait_random_exponential(multiplier=1, min=4, max=40), stop=stop_after_attempt(7)) 
async def generate_explanation_with_retry(prompt: str) -> str:
    """Helper function to call Gemini API with retries."""
    try:
        response = await asyncio.to_thread(gemini_model.generate_content, prompt)
        if not response or not response.text:
             # Log the prompt partial to help debug empty responses
             print(f"Warning: LLM returned empty response after retry attempt. Prompt partial: {prompt[:200]}...")
             raise ValueError("LLM returned empty response")
        return response.text
    except Exception as e:
        # Log the specific error type and message on *each* failed attempt
        print(f"LLM attempt failed with exception: {type(e).__name__}: {e}")
        # Re-raise the exception so tenacity can handle the retry
        raise e

# --- Helper function to wrap task with semaphore ---
async def semaphored_generate_explanation(prompt: str) -> str:
    """Acquire semaphore, then call the retry-wrapped explanation function."""
    async with llm_semaphore: # Acquire the semaphore, wait if MAX_CONCURRENT_LLM_CALLS is reached
        #print(f"Semaphore acquired. Calling LLM (active: {MAX_CONCURRENT_LLM_CALLS - llm_semaphore._value}/{MAX_CONCURRENT_LLM_CALLS})...")
        result = await generate_explanation_with_retry(prompt) # Call the function with retries
        #print("Semaphore released.")
        return result


@app.get("/get_test_result/{result_id}", response_model=TestResultAnalysis)
async def get_test_result_analysis(result_id: str):
    try:
        obj_result_id = ObjectId(result_id)
    except InvalidId:
        raise HTTPException(status_code=400, detail=f"Invalid result ID format: {result_id}")

    test_result = await test_results_collection1.find_one({"_id": obj_result_id})

    if not test_result:
        raise HTTPException(status_code=404, detail=f"Test result with ID '{result_id}' not found.")
    test_result_id_str = str(test_result['_id']) # Store it

    question_set_id_str = test_result.get("question_set_id")
    if not question_set_id_str:
         raise HTTPException(status_code=500, detail="Corrupted test result data: Missing question set ID.")

    try:
        obj_question_set_id = ObjectId(question_set_id_str)
    except InvalidId:
        raise HTTPException(status_code=500, detail=f"Corrupted test result data: Invalid question set ID format: {question_set_id_str}")

    question_set_data = await question_sets_collection.find_one({"_id": obj_question_set_id})

    if not question_set_data:
        print(f"Original question set with ObjectId '{obj_question_set_id}' not found for test result {test_result_id_str}.")
        raise HTTPException(status_code=500, detail=f"Original question set not found for this result.")

    if '_id' in question_set_data and isinstance(question_set_data['_id'], ObjectId):
         question_set_data['_id'] = str(question_set_data['_id'])

    try:
         original_question_set = QuestionSet(**question_set_data)
    except Exception as e:
         print(f"Error validating original question set {question_set_id_str} for result {test_result_id_str}: {e}")
         raise HTTPException(status_code=500, detail=f"Error processing original question set data.")

    student_answers = test_result.get("answers", {})

    explanation_tasks = [] 
    incorrect_question_indices = [] 

    # First pass: Identify questions needing explanations and create *semaphored* tasks
    print("Identifying questions needing explanations and creating semaphored tasks...")
    for index, question in enumerate(original_question_set.questions):
        question_id = question.id
        student_selected_option_id = student_answers.get(question_id)
        correct_option_id = question.correct_option_id

        is_correct = (student_selected_option_id == correct_option_id)

        # Only create a task if the answer is incorrect and was answered
        if not is_correct and student_selected_option_id is not None and student_selected_option_id != "Invalid Option ID":
             # Build the prompt
             prompt = f"""
Please explain the correct answer for the following multiple-choice question and why the student's selected answer is incorrect.

Question: {question.question_text}

Options:
"""
             for opt in question.options:
                  prompt += f"- {opt.id}: {opt.text}\n"

             correct_option_text = next(
                 (opt.text for opt in question.options if opt.id == correct_option_id),
                 "N/A"
             )
             student_selected_option_text = next(
                 (opt.text for opt in question.options if opt.id == student_selected_option_id),
                 "Not Answered" # Should not happen here due to outer check, but defensive
             )

             prompt += f"""
Correct Answer: {correct_option_text}
Student's Answer: {student_selected_option_id}: {student_selected_option_text}

Provide a clear explanation focusing on the concept or fact that makes the correct answer right and the student's choice wrong.
Dont Provide long explanation. Provide short explanation
"""
             task = semaphored_generate_explanation(prompt)
             explanation_tasks.append(task)
             incorrect_question_indices.append(index) 

    explanation_results: List[Union[str, Exception]] = [] 

    if explanation_tasks:
        print(f"Running {len(explanation_tasks)} explanation tasks concurrently (max {MAX_CONCURRENT_LLM_CALLS} at a time)...")
        explanation_results = await asyncio.gather(*explanation_tasks, return_exceptions=True)
        print("All explanation tasks completed (or exhausted retries).")
    else:
        print("No incorrect answers, skipping explanation generation.")

    questions_analysis_list = []
    explanation_result_index = 0 

    print("Assembling final result analysis...")
    for index, question in enumerate(original_question_set.questions):
         question_id = question.id
         student_selected_option_id = student_answers.get(question_id)
         correct_option_id = question.correct_option_id

         # Re-determine correctness
         is_correct = (student_selected_option_id == correct_option_id)

         # Find text for options again (or reuse from first pass if stored, but simple to re-find)
         correct_option_text = next(
             (opt.text for opt in question.options if opt.id == correct_option_id),
             "N/A"
         )
         student_selected_option_text = next(
             (opt.text for opt in question.options if opt.id == student_selected_option_id),
             "Not Answered" if student_selected_option_id is None else f"Invalid Option ID: {student_selected_option_id}"
         )


         explanation = None
         # Get the explanation result if this was an incorrect question
         if not is_correct and student_selected_option_id is not None and student_selected_option_id != "Invalid Option ID":
             # Check if the current question's original index is among the incorrect ones
             if index in incorrect_question_indices:
                 # Find the position of this index in the incorrect_question_indices list
                 # This position corresponds to the result index in explanation_results
                 try:
                      result_pos = incorrect_question_indices.index(index)
                      result = explanation_results[result_pos]

                      if isinstance(result, Exception):
                          # If the result is an exception, the LLM call failed even after retries
                          print(f"Explanation failed for question {question_id} after retries. Error: {type(result).__name__}: {result}")
                          explanation = "Could not generate explanation at this time due to API issues."
                      else:
                          # Otherwise, the result is the generated explanation text
                          explanation = result

                 except ValueError:
                      # This case should ideally not happen if logic is correct, but as a safeguard
                      print(f"Error: Question index {index} unexpectedly not found in incorrect_question_indices.")
                      explanation = "Internal error finding explanation result."

         questions_analysis_list.append(QuestionAnalysis(
             question_id=question_id,
             question_text=question.question_text,
             # Convert list of Option model instances back to list of dictionaries
             options=[opt.model_dump() for opt in question.options],
             student_answer_id=student_selected_option_id,
             student_answer_text=student_selected_option_text,
             correct_answer_id=correct_option_id,
             correct_answer_text=correct_option_text,
             is_correct=is_correct,
             explanation=explanation # Use the explanation obtained from the results
         ))

    response_data = TestResultAnalysis(
        test_result_id=test_result_id_str,
        student_id=test_result['student_id'],
        student_name=test_result['student_name'],
        question_set_id=test_result['question_set_id'],
        score=test_result['score'],
        total_questions=test_result['total_questions'],
        submission_time=test_result['submission_time'],
        questions_analysis=questions_analysis_list
    )

    print(f"Finished assembling analysis for test result ID: {test_result_id_str}")
    return response_data

app.mount("/static", StaticFiles(directory="static"), name="static")
DEFAULT_HERO_IMAGE_GRIDFS_ID = 'YOUR_DEFAULT_IMAGE_GRIDFS_ID_BACKEND'

class HowItWorksStep(BaseModel):
    title: str
class ExamStep(BaseModel):
    title: str
class MockTestItem(BaseModel):
    name: str
    description: str 

class FeatureItem(BaseModel):
    name: str
    description: str 

class TestimonialItem(BaseModel):
    quote: str
    author: Optional[str] = None 

class HomepageContent(BaseModel):
    id: Optional[str] = Field(None, alias='_id')
    heroTitle: str = "Prepare for Success in Your University Exams"
    heroSubtitle: str = "Realistic mock tests, instant performance insights, and tailored content based on XYZ University curriculum."
    # This field will now store the GridFS ID
    heroBackgroundImageGridFSId: Optional[str] = None

    aboutTitle: str = "What is UniMockPrep?"
    aboutText: str = "UniMockPrep helps students prepare for exams through targeted, curriculum-aligned mock tests. Whether you're studying engineering, science, or the arts at XYZ University, our platform adapts to your academic goals."
    universityTitle: str = "About University"
    universityText: str = "University is dedicated to academic excellence and student success. Our mock exams are crafted in alignment with XYZ's curriculum, empowering students to achieve top results with confidence."
    howItWorksTitle: str = "How It Works"
    howItWorksSteps: List[HowItWorksStep] = [
        HowItWorksStep(title='Choose Exam'),
        HowItWorksStep(title='Take Test'),
        HowItWorksStep(title='Get Results'),
        HowItWorksStep(title='Analyze Performance')
    ]
    howItWorksTitles: str = " If University Mock Test Exam Available"
    howItWorksStep: List[ExamStep] = [
        ExamStep(title='Check Exam Notice'),
        ExamStep(title='Check Navbar for Exam available, if not available you wont see anything'),
        ExamStep(title='CLick And Pay'),
        ExamStep(title='Click Dowload react native'),
        ExamStep(title='Login With Same Account'),
    ]
    mockTestsTitle: str = "Popular Mock Tests"
    mockTestsList: List[MockTestItem] = [
        MockTestItem(name="Engineering Fundamentals", description="Covers major topics based on XYZ University's curriculum. Great for semester prep!"),
        MockTestItem(name="Business Management", description="Covers major topics based in XYZ University's curriculum. Great for semester prep!"),
        MockTestItem(name="Computer Science", description="Covers major topics based on XYZ University's curriculum. Great for semester prep!")
    ]
    featuresTitle: str = "Platform Features"
    featuresList: List[FeatureItem] = [
        FeatureItem(name="Realistic Exam Environment", description="Benefit from cutting-edge features that improve your learning and retention."),
        FeatureItem(name="Detailed Analytics", description="Benefit from cutting-edge features that improve your learning and retention."),
        FeatureItem(name="Instant Results", description="Benefit from cutting-edge features that improve your learning and retention."),
        FeatureItem(name="Progress Tracking", description="Benefit from cutting-edge features that improve your learning and retention."),
        FeatureItem(name="Multiple Question Types", description="Benefit from cutting-edge features that improve your learning and retention."),
        FeatureItem(name="University Aligned Content", description="Benefit from cutting-edge features that improve your learning and retention.")
    ]
    testimonialsTitle: str = "What Students Say"
    testimonialsList: List[TestimonialItem] = [
        TestimonialItem(quote="I scored my highest marks thanks to UniMockPrep!", author="Student 1"),
        TestimonialItem(quote="The analytics showed exactly what I needed to improve.", author="Student 2"),
        TestimonialItem(quote="It’s just like taking a real university exam!", author="Student 3")
    ]
    ctaTitle: str = "Ready to Test Your Knowledge?"
    ctaSubtitle: str = "Browse all XYZ University exams and start your journey to success today."

    model_config = ConfigDict(
        populate_by_name=True,
        arbitrary_types_allowed=True,
        json_encoders={ObjectId: str}
    )


@app.get("/api/homepage", response_model=HomepageContent)
async def get_homepage_content():
    if db is None or homepage_content_collection is None:
         raise HTTPException(status_code=500, detail="Database not initialized.")

    content = await homepage_content_collection.find_one({})

    if not content:
        default_content_instance = HomepageContent()
        default_content_data = default_content_instance.model_dump(by_alias=True, exclude_none=True, exclude={'id', 'heroBackgroundImageGridFSId'})

        insert_result = None
        try:
            insert_result = await homepage_content_collection.insert_one(default_content_data)
        except Exception as e:
             raise HTTPException(status_code=500, detail=f"Failed to create default homepage content: {e}")
        content = await homepage_content_collection.find_one({"_id": insert_result.inserted_id})

        if not content:
             raise HTTPException(status_code=500, detail="Failed to retrieve newly created homepage content.")
    else:
        print("Existing homepage content found.")
        pass # Proceed with existing content
    if not content.get("heroBackgroundImageGridFSId"):
        print(f"heroBackgroundImageGridFSId missing in document. Providing default ID: {DEFAULT_HERO_IMAGE_GRIDFS_ID}")
        # Set the default GridFS ID in the content dictionary
        content["heroBackgroundImageGridFSId"] = DEFAULT_HERO_IMAGE_GRIDFS_ID
    else:
        print(f"heroBackgroundImageGridFSId found: {content.get('heroBackgroundImageGridFSId')}")

    if content and '_id' in content:
        content['_id'] = str(content['_id'])
    elif content is None:
        # This case should be handled by the initial check, but defensive check
        raise HTTPException(status_code=500, detail="Homepage content is unexpectedly None after fetch/creation.")
    else:
        # Should not happen if find_one returns a document
        raise HTTPException(status_code=500, detail="Document missing _id field after fetch/creation.")

    # Use model_validate for Pydantic V2+
    return HomepageContent.model_validate(content)


# --- Endpoint to Create Homepage Content (Admin only) ---
@app.post("/api/homepage", response_model=HomepageContent, status_code=201, dependencies=[Depends(get_current_admin)])
async def create_homepage_content(content: HomepageContent):
    """Create the initial homepage content document (Admin only)."""
    # Check if database connection is initialized
    if db is None or homepage_content_collection is None:
         raise HTTPException(status_code=500, detail="Database not initialized.")

    existing_content = await homepage_content_collection.find_one({})
    if existing_content:
        raise HTTPException(status_code=409, detail="Homepage content already exists.")
    content_data = content.model_dump(by_alias=True, exclude_none=True, exclude={'id'})

    insert_result = await homepage_content_collection.insert_one(content_data)
    created_content = await homepage_content_collection.find_one({"_id": insert_result.inserted_id})
    if created_content:
        created_content['_id'] = str(created_content['_id'])
        return HomepageContent.model_validate(created_content)
    else:
        raise HTTPException(status_code=500, detail="Failed to retrieve created homepage content.")


# --- Endpoint to Update Homepage Content (Admin only) ---
@app.put("/api/homepage", response_model=HomepageContent, dependencies=[Depends(get_current_admin)])
async def update_homepage_content(content: HomepageContent):
    """Update the homepage content document (Admin only)."""
    if db is None or homepage_content_collection is None:
         raise HTTPException(status_code=500, detail="Database not initialized.")

    existing_content = await homepage_content_collection.find_one({})
    if not existing_content:
        raise HTTPException(status_code=404, detail="Homepage content not found.")

    existing_id_obj = existing_content["_id"]

    # Prepare update data, excluding 'id'
    update_data = content.model_dump(by_alias=True, exclude_none=True, exclude={'id'})

    if not update_data:
        print("PUT /api/homepage received empty update data (after excluding 'id').")
        existing_content['_id'] = str(existing_content['_id'])
        return HomepageContent.model_validate(existing_content)

    update_result = await homepage_content_collection.update_one(
        {"_id": existing_id_obj},
        {"$set": update_data}
    )

    # Check if the document was actually modified
    if update_result.modified_count == 0:
         print(f"PUT /api/homepage: Document matched but not modified. Data sent: {update_data}")
         # Return the existing content if no changes were made
         existing_content_refetched = await homepage_content_collection.find_one({"_id": existing_id_obj})
         if existing_content_refetched:
              existing_content_refetched['_id'] = str(existing_content_refetched['_id'])
              return HomepageContent.model_validate(existing_content_refetched)
         else:
              # Should not happen if matched_count was > 0
              raise HTTPException(status_code=500, detail="Failed to retrieve homepage content after non-modifying update.")


    updated_content = await homepage_content_collection.find_one({"_id": existing_id_obj})
    if updated_content:
        updated_content['_id'] = str(updated_content['_id'])
        print("PUT /api/homepage: Document updated successfully.")
        return HomepageContent.model_validate(updated_content)
    else:
        raise HTTPException(status_code=500, detail="Failed to retrieve updated homepage content.")

@app.post("/api/homepage/hero-background-image", response_model=HomepageContent, dependencies=[Depends(get_current_admin)])
async def upload_hero_background_image_gridfs(file: UploadFile = File(...)):
    # Check if database connection and GridFS are successful
    if db is None or homepage_content_collection is None or fs is None:
         raise HTTPException(status_code=500, detail="Database or GridFS not initialized.")

    # Validate file type
    if file.content_type not in ["image/jpeg", "image/png", "image/gif", "image/webp"]:
        raise HTTPException(status_code=400, detail="Invalid image type. Only JPG, PNG, GIF, and WEBP are allowed.")

    # --- 1. Find the existing content and old GridFS ID BEFORE uploading the new file ---
    existing_content = await homepage_content_collection.find_one({})
    # Get the existing GridFS ID
    existing_gridfs_id_str = existing_content.get("heroBackgroundImageGridFSId") if existing_content else None
    old_gridfs_id = None

    # Convert the stored string ID back to ObjectId if it exists
    if existing_gridfs_id_str:
        try:
            old_gridfs_id = ObjectId(existing_gridfs_id_str)
            print(f"Identified potential old GridFS ID: {old_gridfs_id}")
        except Exception as e:
             print(f"Error parsing old GridFS ID string {existing_gridfs_id_str}: {e}")
             old_gridfs_id = None # Ensure old_gridfs_id is None if parsing fails

    if old_gridfs_id and str(old_gridfs_id) != DEFAULT_HERO_IMAGE_GRIDFS_ID:
        try:
            await fs.delete(old_gridfs_id)
            print(f"Successfully deleted old GridFS file with ID: {old_gridfs_id}")
        except Exception as e:
            print(f"Error deleting old GridFS file with ID {old_gridfs_id}: {e}")
            pass # Continue execution even if old file deletion fails
    elif old_gridfs_id and str(old_gridfs_id) == DEFAULT_HERO_IMAGE_GRIDFS_ID:
        print(f"Old GridFS ID {old_gridfs_id} matches default ID, skipping deletion.")


    # --- 3. Proceed with uploading the new file to GridFS ---
    new_gridfs_id = None # Initialize new_gridfs_id to None
    try:
        # Generate a filename for GridFS (can be the original filename or a unique one)
        gridfs_filename = f"{int(time.time())}_{uuid.uuid4().hex}_{file.filename.replace(' ', '_')}"

        # Upload the file content to GridFS
        new_gridfs_id = await fs.upload_from_stream(
            gridfs_filename,
            file.file,
            # Optional: Add metadata like content type
            metadata={"contentType": file.content_type}
        )
        print(f"Successfully uploaded new file to GridFS with ID: {new_gridfs_id}")

        # --- 4. Find or create the homepage_content document ---
        # We already fetched existing_content at the beginning, but re-fetch if it was None
        if not existing_content:
             print("No existing homepage content found, creating default before update.")
             default_content_instance = HomepageContent()
             default_content_data = default_content_instance.model_dump(by_alias=True, exclude_none=True, exclude={'id', 'heroBackgroundImageGridFSId'})
             insert_result = await homepage_content_collection.insert_one(default_content_data)
             existing_content = await homepage_content_collection.find_one({"_id": insert_result.inserted_id})
             if not existing_content:
                  raise HTTPException(status_code=500, detail="Failed to retrieve homepage content after creation during upload.")
             print(f"Created new homepage content with ID: {existing_content['_id']}")

        # Get the ObjectId of the document to update
        existing_id_obj = existing_content["_id"]

        # --- 5. Update the document with the NEW GridFS file ID ---
        print(f"Attempting to update homepage content ID {existing_id_obj} with new GridFS ID: {new_gridfs_id}")
        update_result = await homepage_content_collection.update_one(
            {"_id": existing_id_obj},
            {"$set": {"heroBackgroundImageGridFSId": str(new_gridfs_id)}} # Store the ObjectId as a string
        )
        print(f"Update result: Matched Count = {update_result.matched_count}, Modified Count = {update_result.modified_count}")


        # --- 6. Verify update and return the updated document ---
        if update_result.modified_count == 1:
            print("Database update successful.")
            updated_content = await homepage_content_collection.find_one({"_id": existing_id_obj})
            if updated_content:
                 # Convert ObjectId to string for Pydantic model
                 updated_content['_id'] = str(updated_content['_id'])
                 print("Returning updated homepage content after upload.")
                 return HomepageContent.model_validate(updated_content)
            else:
                 print("Database update reported success, but failed to retrieve updated document after upload.")
                 raise HTTPException(status_code=500, detail="Failed to retrieve homepage content after updating GridFS ID.")
        else:
             print("Database update reported no modifications after upload.")
             updated_content = await homepage_content_collection.find_one({"_id": existing_id_obj})
             if updated_content and updated_content.get("heroBackgroundImageGridFSId") == str(new_gridfs_id):
                  print("Document already had the correct GridFS ID after upload.")
                  updated_content['_id'] = str(updated_content['_id'])
                  return HomepageContent.model_validate(updated_content)
             else:
                  print("Database update failed unexpectedly after upload.")
                  raise HTTPException(status_code=500, detail="Failed to update homepage content with new GridFS ID after upload.")


    except Exception as e:
        print(f"An error occurred during GridFS upload or database update: {e}")
        if new_gridfs_id:
            try:
                await fs.delete(new_gridfs_id)
                print(f"Cleaned up newly uploaded GridFS file {new_gridfs_id} due to error.")
            except Exception as cleanup_error:
                 print(f"Error cleaning up new GridFS file {new_gridfs_id}: {cleanup_error}")
        raise HTTPException(status_code=500, detail=f"Failed to upload image to GridFS: {e}")


# --- Include the GridFS Image Serving Endpoint ---
# Ensure db and fs are initialized before use
@app.get("/api/homepage/hero-background-image/{file_id}")
async def get_hero_background_image_gridfs(file_id: str):
    if db is None or fs is None:
         raise HTTPException(status_code=500, detail="Database or GridFS not initialized.")

    try:
        object_id = ObjectId(file_id)
        gridfs_file = await fs.open_download_stream(object_id)

        content_type = gridfs_file.metadata.get("contentType", "application/octet-stream")

        from fastapi.responses import StreamingResponse
        return StreamingResponse(gridfs_file, media_type=content_type)

    except Exception as e:
        print(f"Error serving GridFS file {file_id}: {e}")
        raise HTTPException(status_code=404, detail="Image not found")

class NavItemSetting(BaseModel):
    id: Optional[str] = Field(alias="_id", default=None) 
    setting_name: str = "show_new_nav_item" 
    value: bool 

@app.get("/settings/show-new-nav-item", response_model=NavItemSetting)
async def get_show_new_nav_item_setting():
    """Fetches the current setting for showing the new navigation item."""
    setting = await settings_collection.find_one({"setting_name": "show_new_nav_item"})

    if not setting:
        default_value = False
        default_setting_data = {"setting_name": "show_new_nav_item", "value": default_value}
        insert_result = await settings_collection.insert_one(default_setting_data)
        setting = await settings_collection.find_one({"_id": insert_result.inserted_id})
        # if not setting:
        #      raise HTTPException(status_code=500, detail="Failed to retrieve default nav item setting after insertion.")

    setting_dict = dict(setting)
    setting_dict['_id'] = str(setting_dict['_id'])

    return NavItemSetting(**setting_dict)


@app.put("/admin/settings/show-new-nav-item", status_code=200, dependencies=[Depends(get_current_admin)])
async def set_show_new_nav_item_setting(
    setting_data: dict = Body(...), 
):
    """Sets the state (True/False) for showing the new navigation item."""
    try:
        new_value = setting_data.get("value")
        if not isinstance(new_value, bool):
            raise ValueError("Value must be a boolean (true or false)")

    except (TypeError, ValueError, AttributeError):
         raise HTTPException(status_code=400, detail="Invalid value provided. Send as {'value': true} or {'value': false}.")

    await settings_collection.update_one(
        {"setting_name": "show_new_nav_item"},
        {"$set": {"value": new_value}},
        upsert=True 
    )
    return {"message": "New nav item visibility updated successfully", "new_value": new_value}
class NavbarConfig(BaseModel):
    show_new_nav_item: bool
    selected_nav_field: Optional[str] = None 

class FieldSelectData(BaseModel):
    field_name: str

@app.get("/settings/navbar-config", response_model=NavbarConfig)
async def get_navbar_config():
    """Fetches the current settings for the new navigation item (visibility and selected field)."""
    try:
        show_nav_setting_doc = await settings_collection.find_one({"setting_name": "show_new_nav_item"})
        show_nav_value = show_nav_setting_doc.get("value", False) if show_nav_setting_doc else False 
        selected_field_setting_doc = await settings_collection.find_one({"setting_name": "selected_nav_field"})
        selected_field_value = selected_field_setting_doc.get("value", None) if selected_field_setting_doc else None 

        return NavbarConfig(
            show_new_nav_item=show_nav_value,
            selected_nav_field=selected_field_value
        )

    except PyMongoError as e:
        raise HTTPException(status_code=500, detail="Database error fetching navbar configuration.")
    except Exception as e:
        raise HTTPException(status_code=500, detail="An unexpected error occurred.")

@app.put("/admin/settings/selected-nav-field", status_code=200, dependencies=[Depends(get_current_admin)])
async def set_selected_nav_field(
    field_data: FieldSelectData, 
):
    """Sets the field name to be displayed in the new navigation item."""
    field_name = field_data.field_name

    if not field_name:
        raise HTTPException(status_code=400, detail="Field name cannot be empty.")

    try:
        await settings_collection.update_one(
            {"setting_name": "selected_nav_field"},
            {"$set": {"value": field_name}},
            upsert=True # Create if it doesn't exist
        )

        return {"message": f"Navigation item field updated successfully to '{field_name}'", "new_field": field_name}

    except PyMongoError as e:
        raise HTTPException(status_code=500, detail="Database error saving selected field.")
    except Exception as e:
        raise HTTPException(status_code=500, detail="An unexpected error occurred.")
class BulkPaymentStatusUpdate(BaseModel):
    """Request model for bulk payment status updates."""
    status: bool 

@app.post("/admin/students/set-all-paid", status_code=200,dependencies=[Depends(get_current_admin)])
async def set_all_students_paid():
    """
    Admin endpoint to set has_paid status to true for all users with role 'student'.
    """
    update_result = await users_collection.update_many(
        {"role": "student"},
        {"$set": {"has_paid": True}}
    )

    return {
        "message": f"Successfully set has_paid to true for {update_result.modified_count} student(s).",
        "modified_count": update_result.modified_count
    }

@app.post("/admin/students/set-all-unpaid", status_code=200,dependencies=[Depends(get_current_admin)])
async def set_all_students_unpaid():
    """
    Admin endpoint to set has_paid status to false for all users with role 'student'.
    """
    update_result = await users_collection.update_many(
        {"role": "student"},
        {"$set": {"has_paid": False}}
    )

    return {
        "message": f"Successfully set has_paid to false for {update_result.modified_count} student(s).",
        "modified_count": update_result.modified_count
    }
class BookMetadata(BaseModel):
    """Pydantic model for book metadata."""
    title: str
    author: str
    file_id: Optional[str] = None 
    filename: Optional[str] = None
    content_type: Optional[str] = None

class BookMetadataInDB(BookMetadata):
    """Model including the MongoDB _id."""
    id: str 

@app.post("/upload/",dependencies=[Depends(get_current_admin)])
async def upload_book(
    title: str = Form(...),
    author: str = Form(...),
    file: UploadFile = File(...)
):
    """
    Uploads a PDF book file and its metadata (Direct Access).
    """
    global db, fs, bookupload
    if db is None or fs is None or bookupload is None:
         raise HTTPException(status_code=500, detail="Database connection or GridFS/Collection not initialized.")

    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    try:
        file_content = await file.read()

        grid_in = fs.open_upload_stream(
            file.filename,
            metadata={"contentType": file.content_type}
        )
        await grid_in.write(file_content)
        await grid_in.close()
        file_id = grid_in._id

        book_data = BookMetadata(
            title=title,
            author=author,
            file_id=str(file_id),
            filename=file.filename,
            content_type=file.content_type
        )
        result = await bookupload.insert_one(book_data.dict())

        return {"message": "Book uploaded successfully", "book_id": str(result.inserted_id)}

    except Exception as e:
        print(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=f"Could not upload book: {e}")


@app.get("/books/")
async def get_all_books():
    """
    Retrieves a list of all book metadata (Direct Access).
    """
    global bookupload
    if bookupload is None:
         raise HTTPException(status_code=500, detail="Database collection not initialized.")

    books = []
    cursor = bookupload.find({}, {"file_id": 0, "filename": 0, "content_type": 0})
    async for book in cursor:
        book['id'] = str(book['_id'])
        del book['_id']
        books.append(BookMetadataInDB(**book))

    return books

@app.get("/books/{book_id}/")
async def get_book(book_id: str):
    """
    Retrieves a specific book file by its metadata ID (Direct Access).
    """
    global db, fs, bookupload
    if db is None or fs is None or bookupload is None:
         raise HTTPException(status_code=500, detail="Database connection or GridFS/Collection not initialized.")

    try:
        book_meta = await bookupload.find_one({"_id": ObjectId(book_id)})
        if not book_meta:
            raise HTTPException(status_code=404, detail="Book metadata not found.")

        file_id = book_meta.get("file_id")
        filename = book_meta.get("filename", "download.pdf")
        content_type = book_meta.get("content_type", "application/pdf")

        if not file_id:
             raise HTTPException(status_code=404, detail="File ID not found for this book.")

        grid_out = await fs.open_download_stream(ObjectId(file_id))

        return StreamingResponse(
            content=grid_out,
            media_type=content_type,
            headers={
                "Content-Disposition": f"attachment; filename=\"{filename}\""
            }
        )

    except ObjectId:
         raise HTTPException(status_code=400, detail="Invalid Book ID format.")
    except Exception as e:
        print(f"Download error: {e}")
        raise HTTPException(status_code=500, detail=f"Could not retrieve book: {e}")

if __name__ == "__main__":
    import uvicorn
    if qdrant_client is None:
        print("WARNING: Qdrant client failed to initialize. Indexing and RAG generation may not work.")
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True) 

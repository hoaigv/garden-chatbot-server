import os
from sqlalchemy import (
    create_engine, Column, String, Text, ForeignKey, DateTime
)
from sqlalchemy.dialects.mysql import CHAR
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
from langchain_core.memory import BaseMemory
from langchain.schema import AIMessage, HumanMessage, BaseMessage
from typing import Any, Dict, List
from pydantic import PrivateAttr


DATABASE_URL = os.getenv("DATABASE_URL")
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base = declarative_base()


class ChatbotSession(Base):
    __tablename__ = "chatbot_sessions"
    id = Column(CHAR(36), primary_key=True)
    chat_tile = Column(String(512), nullable=False)
    user_id = Column(CHAR(36), nullable=False)
    logs = relationship("ChatbotLog", back_populates="session")

class ChatbotLog(Base):
    __tablename__ = "chatbot_logs"
    id = Column(CHAR(36), primary_key=True)
    user_message = Column(Text)
    bot_response = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    session_id = Column(CHAR(36), ForeignKey("chatbot_sessions.id"), nullable=False)
    session = relationship("ChatbotSession", back_populates="logs")


class MySQLMemory(BaseMemory):
    """
    LangChain memory adapter backed by chatbot_logs table.
    Returns chat_history as a list of BaseMessage for the conversational agent.
    """
    session_id: str  # refers to ChatbotSession.id
    max_turns: int = 20

    _db: Any = PrivateAttr()
    _session_pk: Any = PrivateAttr()

    def __init__(self, session_id: str, max_turns: int = 20):
        super().__init__(session_id=session_id, max_turns=max_turns)
        self._db = SessionLocal()
        session = (
            self._db.query(ChatbotSession)
            .filter(ChatbotSession.id == session_id)
            .first()
        )
        if not session:
            raise ValueError(f"Session id {session_id} not found")
        self._session_pk = session.id

    @property
    def memory_variables(self) -> List[str]:
        return ["chat_history"]

    def load_memory_variables(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return {"chat_history": self._fetch_messages()}

    def _fetch_messages(self) -> List[BaseMessage]:
        logs = (
            self._db.query(ChatbotLog)
            .filter(ChatbotLog.session_id == self._session_pk)
            .order_by(ChatbotLog.created_at.asc())
            .limit(self.max_turns)
            .all()
        )
        messages: List[BaseMessage] = []
        for log in logs:
            messages.append(HumanMessage(content=log.user_message, additional_kwargs={}))
            messages.append(AIMessage(content=log.bot_response, additional_kwargs={}))
        return messages

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> None:
        user_msg = inputs.get("input", "")
        bot_msg = outputs.get("output", "")
        new_log = ChatbotLog(
            id=os.urandom(16).hex(),
            session_id=self._session_pk,
            user_message=user_msg,
            bot_response=bot_msg,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        self._db.add(new_log)
        self._db.commit()

    def clear(self) -> None:
        self._db.query(ChatbotLog).filter(ChatbotLog.session_id == self._session_pk).delete()
        self._db.commit()

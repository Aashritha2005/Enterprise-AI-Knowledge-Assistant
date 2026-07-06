from sqlmodel import create_engine, SQLModel
import os

# In a real app, this would use pydantic-settings
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:password@localhost:5432/insightgpt")

engine = create_engine(DATABASE_URL, echo=True)

def create_db_and_tables():
    SQLModel.metadata.create_all(engine)

"""Promote a registered user: python -m backend.app.make_admin EMAIL"""
import os
import sys

from dotenv import load_dotenv
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from backend.app.db import User

load_dotenv()
with Session(create_engine(os.getenv("DATABASE_URL", "sqlite:///inspection.db"))) as s:
    user = s.scalar(select(User).where(User.email == sys.argv[1].lower()))
    if user is None:
        sys.exit("No such user. Register first.")
    user.role = "admin"
    s.commit()
    print(user.email, "is now an admin")

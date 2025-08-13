from pydantic import BaseModel

class User(BaseModel):
    user_id: int
    username: str

    class Config:
        orm_mode = True
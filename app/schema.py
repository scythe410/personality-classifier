"""Request/response schemas for the personality classifier API.

Field names match the CSV columns exactly. All fields are optional so that raw
records with missing values pass validation - the imputer inside the serialized
pipeline fills any gaps at inference time.
"""
from typing import Optional

from pydantic import BaseModel, Field


class PersonalityFeatures(BaseModel):
    """One raw survey record, in the same shape as a row of the source CSV."""

    Time_spent_Alone: Optional[float] = None
    Stage_fear: Optional[str] = None
    Social_event_attendance: Optional[float] = None
    Going_outside: Optional[float] = None
    Drained_after_socializing: Optional[str] = None
    Friends_circle_size: Optional[float] = None
    Post_frequency: Optional[float] = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "Time_spent_Alone": 9.0,
                "Stage_fear": "Yes",
                "Social_event_attendance": 1.0,
                "Going_outside": 1.0,
                "Drained_after_socializing": "Yes",
                "Friends_circle_size": 2.0,
                "Post_frequency": 1.0,
            }
        }
    }


class PredictionResponse(BaseModel):
    personality: str = Field(..., description="Predicted class: 'Introvert' or 'Extrovert'.")
    probability_introvert: float = Field(
        ..., ge=0.0, le=1.0, description="Model probability that the record is Introvert."
    )

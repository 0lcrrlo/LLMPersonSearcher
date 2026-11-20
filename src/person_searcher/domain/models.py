from typing import List, Literal, Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator


class ItemCondition(BaseModel):
    category: str = Field(description="Item category, such as upper_body or bag")
    colors: List[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("colors", "color"),
    )
    item_type: str = Field(
        default="",
        validation_alias=AliasChoices("item_type", "type"),
    )


class PersonSearchCondition(BaseModel):
    clothing: List[ItemCondition] = Field(default_factory=list)
    accessories: List[ItemCondition] = Field(default_factory=list)
    gender: str = Field(
        default="",
        description="Apparent visual gender presentation, when explicitly requested",
    )
    age_group: str = Field(
        default="",
        description="Coarse visible age group: child, teen, adult, or older_adult",
    )


class PersonAttribute(BaseModel):
    """One normalized visual attribute belonging to one detection."""

    detection_id: int
    attribute_group: Literal["clothing", "accessories"]
    category: str
    color: Optional[str] = None
    item_type: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    source: str = "vision"


class ExtractedItem(BaseModel):
    """One vision model prediction for visible clothing or an accessory."""

    model_config = ConfigDict(extra="forbid")

    category: str
    colors: List[str] = Field(default_factory=list)
    item_type: str = ""
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("category")
    @classmethod
    def normalize_category(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("category must not be empty")
        return value

    @field_validator("item_type")
    @classmethod
    def normalize_item_type(cls, value: str) -> str:
        return value.strip()

    @field_validator("colors")
    @classmethod
    def normalize_colors(cls, values: List[str]) -> List[str]:
        normalized = [value.strip() for value in values]
        if any(not value for value in normalized):
            raise ValueError("colors must not contain empty values")
        return normalized

    @field_validator("confidence", mode="before")
    @classmethod
    def reject_non_numeric_confidence(cls, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("confidence must be a number between 0 and 1")
        return value


class VisualAttributeExtraction(BaseModel):
    """Structured output from an image attribute extractor."""

    model_config = ConfigDict(extra="forbid")

    clothing: List[ExtractedItem] = Field(default_factory=list)
    accessories: List[ExtractedItem] = Field(default_factory=list)
    apparent_gender: Optional[Literal["feminine", "masculine", "androgynous"]] = None
    gender_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    age_group: Optional[Literal["child", "teen", "adult", "older_adult"]] = None
    age_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @field_validator("gender_confidence", "age_confidence", mode="before")
    @classmethod
    def reject_non_numeric_demographic_confidence(cls, value):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError("confidence must be a number between 0 and 1")
        return value

    @model_validator(mode="after")
    def validate_demographic_confidences(self) -> "VisualAttributeExtraction":
        if (self.apparent_gender is None) != (self.gender_confidence is None):
            raise ValueError("apparent_gender and gender_confidence must be provided together")
        if (self.age_group is None) != (self.age_confidence is None):
            raise ValueError("age_group and age_confidence must be provided together")
        return self


class PersonDemographicAttribute(BaseModel):
    """Coarse appearance-based estimate linked to one detection and source."""

    detection_id: int
    apparent_gender: Optional[Literal["feminine", "masculine", "androgynous"]] = None
    age_group: Optional[Literal["child", "teen", "adult", "older_adult"]] = None
    gender_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    age_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    source: str

    @model_validator(mode="after")
    def require_a_demographic_value(self) -> "PersonDemographicAttribute":
        if self.apparent_gender is None and self.age_group is None:
            raise ValueError("at least one demographic estimate is required")
        if (self.apparent_gender is None) != (self.gender_confidence is None):
            raise ValueError("apparent_gender and gender_confidence must be provided together")
        if (self.age_group is None) != (self.age_confidence is None):
            raise ValueError("age_group and age_confidence must be provided together")
        return self

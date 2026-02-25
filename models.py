"""
Data models for the Grocery Management System
"""
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
from enum import Enum


class Category(str, Enum):
    """Grocery item categories"""
    PRODUCE = "produce"
    DAIRY = "dairy"
    MEAT = "meat"
    SEAFOOD = "seafood"
    BAKERY = "bakery"
    FROZEN = "frozen"
    BEVERAGES = "beverages"
    SNACKS = "snacks"
    PANTRY = "pantry"
    HOUSEHOLD = "household"
    PERSONAL_CARE = "personal_care"
    OTHER = "other"


class Unit(str, Enum):
    """Measurement units for grocery items"""
    PIECE = "piece"
    KG = "kg"
    GRAM = "gram"
    LITER = "liter"
    MILLILITER = "ml"
    PACK = "pack"
    BOTTLE = "bottle"
    CAN = "can"
    BOX = "box"
    BAG = "bag"


class GroceryItem(BaseModel):
    """Model for a grocery item"""
    id: Optional[int] = None
    name: str = Field(..., min_length=1, max_length=100)
    category: Category
    quantity: float = Field(..., gt=0)
    unit: Unit
    price: Optional[float] = Field(None, ge=0)
    expiry_date: Optional[str] = None
    notes: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    is_in_cart: bool = False
    
    class Config:
        json_schema_extra = {
            "example": {
                "name": "Apples",
                "category": "produce",
                "quantity": 2,
                "unit": "kg",
                "price": 5.99,
                "expiry_date": "2024-03-01",
                "notes": "Fresh red apples"
            }
        }


class ShoppingList(BaseModel):
    """Model for a shopping list"""
    id: Optional[int] = None
    name: str = Field(..., min_length=1, max_length=100)
    items: List[GroceryItem] = []
    created_at: Optional[str] = None
    is_active: bool = True


class LLMQuery(BaseModel):
    """Model for LLM queries"""
    query: str = Field(..., min_length=1)
    context: Optional[str] = None


class LLMResponse(BaseModel):
    """Model for LLM responses"""
    response: str
    action: Optional[str] = None
    items_affected: Optional[List[GroceryItem]] = None
    suggestions: Optional[List[str]] = None


class InventoryStats(BaseModel):
    """Model for inventory statistics"""
    total_items: int
    total_value: float
    items_by_category: dict
    low_stock_items: List[GroceryItem]
    expiring_soon: List[GroceryItem]
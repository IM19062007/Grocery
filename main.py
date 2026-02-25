"""
Grocery Management System with LLM Integration
FastAPI backend with natural language processing
"""
from fastapi import FastAPI, HTTPException, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from typing import List, Optional
from contextlib import asynccontextmanager
import os

from models import GroceryItem, ShoppingList, LLMQuery, LLMResponse, Category, Unit
from database import Database
from llm_engine import GroceryLLMEngine


# Global instances
db: Database = None
llm_engine: GroceryLLMEngine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    global db, llm_engine
    
    # Startup
    db = Database()
    api_key = os.getenv("OPENAI_API_KEY")
    llm_engine = GroceryLLMEngine(db, api_key=api_key)
    print("✅ Grocery Management System started!")
    
    yield
    
    # Shutdown
    print("👋 Shutting down...")


# Create FastAPI app
app = FastAPI(
    title="Grocery Management System",
    description="LLM-powered grocery inventory management",
    version="1.0.0",
    lifespan=lifespan
)

# Setup templates
templates = Jinja2Templates(directory="templates")


# ============ WEB INTERFACE ============

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Home page with chat interface"""
    stats = db.get_inventory_stats()
    suggestions = llm_engine.get_smart_suggestions()
    
    return templates.TemplateResponse("index.html", {
        "request": request,
        "stats": stats,
        "suggestions": suggestions,
        "categories": [c.value for c in Category],
        "units": [u.value for u in Unit]
    })


@app.get("/inventory", response_class=HTMLResponse)
async def inventory_page(request: Request, category: Optional[str] = None):
    """Inventory management page"""
    items = db.get_all_items(category=category)
    stats = db.get_inventory_stats()
    
    return templates.TemplateResponse("inventory.html", {
        "request": request,
        "items": items,
        "stats": stats,
        "categories": [c.value for c in Category],
        "units": [u.value for u in Unit],
        "selected_category": category
    })


@app.get("/chat", response_class=HTMLResponse)
async def chat_page(request: Request):
    """Chat interface page"""
    suggestions = llm_engine.get_smart_suggestions()
    
    return templates.TemplateResponse("chat.html", {
        "request": request,
        "suggestions": suggestions
    })


# ============ API ENDPOINTS ============

# Grocery Items API

@app.post("/api/items", response_model=GroceryItem)
async def create_item(item: GroceryItem):
    """Create a new grocery item"""
    return db.create_item(item)


@app.get("/api/items", response_model=List[GroceryItem])
async def get_items(category: Optional[str] = None, search: Optional[str] = None):
    """Get all grocery items with optional filtering"""
    if search:
        return db.search_items(search)
    return db.get_all_items(category=category)


@app.get("/api/items/{item_id}", response_model=GroceryItem)
async def get_item(item_id: int):
    """Get a specific grocery item"""
    item = db.get_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    return item


@app.put("/api/items/{item_id}", response_model=GroceryItem)
async def update_item(item_id: int, item: GroceryItem):
    """Update a grocery item"""
    updated = db.update_item(item_id, item)
    if not updated:
        raise HTTPException(status_code=404, detail="Item not found")
    return updated


@app.delete("/api/items/{item_id}")
async def delete_item(item_id: int):
    """Delete a grocery item"""
    deleted = db.delete_item(item_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Item not found")
    return {"message": "Item deleted successfully"}


@app.post("/api/items/{item_id}/toggle-cart")
async def toggle_cart(item_id: int):
    """Toggle item in shopping cart"""
    item = db.get_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    
    item.is_in_cart = not item.is_in_cart
    updated = db.update_item(item_id, item)
    return updated


# Statistics API

@app.get("/api/stats")
async def get_stats():
    """Get inventory statistics"""
    return db.get_inventory_stats()


# LLM Chat API

@app.post("/api/chat", response_model=LLMResponse)
async def chat(query: LLMQuery):
    """Process natural language query"""
    return llm_engine.process_query(query)


@app.post("/api/chat/simple")
async def chat_simple(message: str = Form(...)):
    """Simple chat endpoint for form submissions"""
    query = LLMQuery(query=message)
    response = llm_engine.process_query(query)
    return response


# Bulk Operations API

@app.post("/api/bulk/add")
async def bulk_add_items(items: List[GroceryItem]):
    """Add multiple items at once"""
    created_items = []
    for item in items:
        created = db.create_item(item)
        created_items.append(created)
    return {"message": f"Added {len(created_items)} items", "items": created_items}


@app.post("/api/bulk/delete")
async def bulk_delete_items(item_ids: List[int]):
    """Delete multiple items at once"""
    deleted_count = 0
    for item_id in item_ids:
        if db.delete_item(item_id):
            deleted_count += 1
    return {"message": f"Deleted {deleted_count} items"}


# Search API

@app.get("/api/search")
async def search_items(q: str):
    """Search items by query"""
    items = db.search_items(q)
    return {"query": q, "results": items, "count": len(items)}


# Category and Unit Info

@app.get("/api/categories")
async def get_categories():
    """Get all available categories"""
    return [{"value": c.value, "name": c.name} for c in Category]


@app.get("/api/units")
async def get_units():
    """Get all available units"""
    return [{"value": u.value, "name": u.name} for u in Unit]


# Health Check

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "database": "connected",
        "llm_engine": "active"
    }


# ============ ERROR HANDLERS ============

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle general exceptions"""
    return JSONResponse(
        status_code=500,
        content={"message": "An error occurred", "detail": str(exc)}
    )


# Run the application
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
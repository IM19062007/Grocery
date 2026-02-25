"""
LLM Engine for natural language grocery management
Uses a rule-based approach with extensibility for OpenAI/Anthropic APIs
"""
import re
import json
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
from models import GroceryItem, Category, Unit, LLMQuery, LLMResponse
from database import Database


class GroceryLLMEngine:
    """
    LLM-powered engine for grocery management
    Can work with or without external LLM API
    """
    
    def __init__(self, db: Database, api_key: Optional[str] = None):
        self.db = db
        self.api_key = api_key
        self.use_external_llm = api_key is not None
        
        # Common grocery items database for categorization
        self.category_keywords = {
            Category.PRODUCE: ['apple', 'banana', 'orange', 'tomato', 'potato', 'onion', 'carrot', 'lettuce', 'spinach', 'broccoli', 'cucumber', 'pepper', 'fruit', 'vegetable'],
            Category.DAIRY: ['milk', 'cheese', 'yogurt', 'butter', 'cream', 'egg', 'curd'],
            Category.MEAT: ['chicken', 'beef', 'pork', 'mutton', 'lamb', 'turkey'],
            Category.SEAFOOD: ['fish', 'shrimp', 'prawn', 'salmon', 'tuna', 'crab'],
            Category.BAKERY: ['bread', 'cake', 'pastry', 'croissant', 'muffin', 'bun'],
            Category.FROZEN: ['ice cream', 'frozen', 'pizza', 'nuggets'],
            Category.BEVERAGES: ['water', 'juice', 'soda', 'coffee', 'tea', 'cola'],
            Category.SNACKS: ['chips', 'cookies', 'biscuit', 'chocolate', 'candy', 'nuts'],
            Category.PANTRY: ['rice', 'flour', 'sugar', 'salt', 'oil', 'pasta', 'noodles', 'cereal'],
            Category.HOUSEHOLD: ['soap', 'detergent', 'cleaner', 'paper', 'tissue'],
            Category.PERSONAL_CARE: ['shampoo', 'toothpaste', 'soap', 'lotion', 'cream']
        }
        
        # Unit detection patterns
        self.unit_patterns = {
            Unit.KG: [r'(\d+(?:\.\d+)?)\s*(kg|kilogram|kilo)s?'],
            Unit.GRAM: [r'(\d+(?:\.\d+)?)\s*(g|gram|grams)'],
            Unit.LITER: [r'(\d+(?:\.\d+)?)\s*(l|liter|litre|liters|litres)'],
            Unit.MILLILITER: [r'(\d+(?:\.\d+)?)\s*(ml|milliliter|millilitre)'],
            Unit.PIECE: [r'(\d+(?:\.\d+)?)\s*(pc|piece|pieces|count)'],
            Unit.PACK: [r'(\d+(?:\.\d+)?)\s*(pack|packs|packet|packets)'],
            Unit.BOTTLE: [r'(\d+(?:\.\d+)?)\s*(bottle|bottles)'],
            Unit.CAN: [r'(\d+(?:\.\d+)?)\s*(can|cans)'],
            Unit.BOX: [r'(\d+(?:\.\d+)?)\s*(box|boxes)'],
            Unit.BAG: [r'(\d+(?:\.\d+)?)\s*(bag|bags)']
        }
    
    def process_query(self, query: LLMQuery) -> LLMResponse:
        """
        Process a natural language query and return appropriate response
        """
        text = query.query.lower().strip()
        
        # Determine intent
        intent = self._detect_intent(text)
        
        # Process based on intent
        if intent == "add_item":
            return self._handle_add_item(text)
        elif intent == "remove_item":
            return self._handle_remove_item(text)
        elif intent == "search":
            return self._handle_search(text)
        elif intent == "list_items":
            return self._handle_list_items(text)
        elif intent == "stats":
            return self._handle_stats()
        elif intent == "update_item":
            return self._handle_update_item(text)
        elif intent == "shopping_list":
            return self._handle_shopping_list(text)
        elif intent == "expiry_check":
            return self._handle_expiry_check()
        elif intent == "low_stock":
            return self._handle_low_stock()
        else:
            return self._handle_general_query(text, query.context)
    
    def _detect_intent(self, text: str) -> str:
        """Detect the user's intent from the query"""
        add_patterns = ['add', 'buy', 'purchase', 'get', 'need', 'want', 'pick up']
        remove_patterns = ['remove', 'delete', 'throw away', 'discard', 'finished', 'used up', 'empty']
        search_patterns = ['find', 'search', 'look for', 'where is', 'do i have']
        list_patterns = ['show', 'list', 'what do i have', 'inventory', 'display']
        stats_patterns = ['stats', 'statistics', 'summary', 'total', 'how much', 'value']
        update_patterns = ['update', 'change', 'modify', 'edit', 'set']
        shopping_patterns = ['shopping list', 'cart', 'to buy', 'grocery list']
        expiry_patterns = ['expir', 'expire', 'going bad', 'rotten', 'fresh']
        low_stock_patterns = ['low', 'running out', 'almost empty', 'need more']
        
        for pattern in add_patterns:
            if pattern in text:
                return "add_item"
        
        for pattern in remove_patterns:
            if pattern in text:
                return "remove_item"
        
        for pattern in search_patterns:
            if pattern in text:
                return "search"
        
        for pattern in list_patterns:
            if pattern in text:
                return "list_items"
        
        for pattern in stats_patterns:
            if pattern in text:
                return "stats"
        
        for pattern in update_patterns:
            if pattern in text:
                return "update_item"
        
        for pattern in shopping_patterns:
            if pattern in text:
                return "shopping_list"
        
        for pattern in expiry_patterns:
            if pattern in text:
                return "expiry_check"
        
        for pattern in low_stock_patterns:
            if pattern in text:
                return "low_stock"
        
        return "general"
    
    def _extract_item_name(self, text: str) -> str:
        """Extract item name from query"""
        # Remove common words
        words_to_remove = [
            'add', 'buy', 'purchase', 'get', 'need', 'want', 'some', 'a', 'an', 'the',
            'of', 'please', 'can you', 'i', 'me', 'my', 'to', 'from', 'in', 'on'
        ]
        
        cleaned = text
        for word in words_to_remove:
            cleaned = cleaned.replace(word, '')
        
        # Remove quantity and unit patterns
        cleaned = re.sub(r'\d+(?:\.\d+)?\s*(kg|g|ml|l|pieces?|packs?|bottles?|cans?|boxes?|bags?)', '', cleaned)
        cleaned = re.sub(r'\d+', '', cleaned)
        
        return cleaned.strip()
    
    def _extract_quantity_and_unit(self, text: str) -> Tuple[float, Unit]:
        """Extract quantity and unit from text"""
        for unit, patterns in self.unit_patterns.items():
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    quantity = float(match.group(1))
                    return quantity, unit
        
        # Default: look for any number
        match = re.search(r'(\d+(?:\.\d+)?)', text)
        if match:
            return float(match.group(1)), Unit.PIECE
        
        return 1.0, Unit.PIECE
    
    def _categorize_item(self, item_name: str) -> Category:
        """Categorize item based on name"""
        item_lower = item_name.lower()
        
        for category, keywords in self.category_keywords.items():
            for keyword in keywords:
                if keyword in item_lower:
                    return category
        
        return Category.OTHER
    
    def _handle_add_item(self, text: str) -> LLMResponse:
        """Handle add item intent"""
        # Extract item details
        item_name = self._extract_item_name(text)
        quantity, unit = self._extract_quantity_and_unit(text)
        category = self._categorize_item(item_name)
        
        # Create item
        item = GroceryItem(
            name=item_name.title(),
            category=category,
            quantity=quantity,
            unit=unit
        )
        
        # Save to database
        saved_item = self.db.create_item(item)
        
        return LLMResponse(
            response=f"Added {saved_item.name} ({saved_item.quantity} {saved_item.unit.value}) to your inventory under {saved_item.category.value}.",
            action="add",
            items_affected=[saved_item],
            suggestions=[
                f"Set a price for {saved_item.name}",
                f"Add expiry date for {saved_item.name}",
                "Add more items"
            ]
        )
    
    def _handle_remove_item(self, text: str) -> LLMResponse:
        """Handle remove item intent"""
        item_name = self._extract_item_name(text)
        
        # Search for items
        items = self.db.search_items(item_name)
        
        if not items:
            return LLMResponse(
                response=f"Couldn't find any item matching '{item_name}' in your inventory.",
                suggestions=["Check the item name", "List all items to see what's available"]
            )
        
        # Remove the first matching item
        removed = self.db.delete_item(items[0].id)
        
        if removed:
            return LLMResponse(
                response=f"Removed {items[0].name} from your inventory.",
                action="remove",
                items_affected=[items[0]]
            )
        
        return LLMResponse(response="Failed to remove item. Please try again.")
    
    def _handle_search(self, text: str) -> LLMResponse:
        """Handle search intent"""
        item_name = self._extract_item_name(text)
        items = self.db.search_items(item_name)
        
        if items:
            item_list = "\n".join([f"- {item.name}: {item.quantity} {item.unit.value}" for item in items[:5]])
            return LLMResponse(
                response=f"Found {len(items)} item(s) matching '{item_name}':\n{item_list}",
                items_affected=items
            )
        
        return LLMResponse(
            response=f"No items found matching '{item_name}'.",
            suggestions=["Try a different search term", "Add this item to your inventory"]
        )
    
    def _handle_list_items(self, text: str) -> LLMResponse:
        """Handle list items intent"""
        items = self.db.get_all_items()
        
        if not items:
            return LLMResponse(
                response="Your inventory is empty. Start by adding some items!",
                suggestions=["Add milk", "Add 2 kg rice", "Add 6 eggs"]
            )
        
        # Group by category
        by_category = {}
        for item in items:
            cat = item.category.value
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(item)
        
        response = f"You have {len(items)} items in your inventory:\n\n"
        for category, cat_items in by_category.items():
            response += f"{category.upper()}:\n"
            for item in cat_items:
                response += f"  - {item.name}: {item.quantity} {item.unit.value}\n"
            response += "\n"
        
        return LLMResponse(
            response=response,
            items_affected=items
        )
    
    def _handle_stats(self) -> LLMResponse:
        """Handle stats intent"""
        stats = self.db.get_inventory_stats()
        
        response = f"""📊 Inventory Statistics:

Total Items: {stats.total_items}
Total Value: ${stats.total_value:.2f}

Items by Category:
"""
        for category, count in stats.items_by_category.items():
            response += f"  - {category}: {count}\n"
        
        if stats.low_stock_items:
            response += f"\n⚠️ Low Stock Items ({len(stats.low_stock_items)}):\n"
            for item in stats.low_stock_items[:5]:
                response += f"  - {item.name}: {item.quantity} {item.unit.value}\n"
        
        if stats.expiring_soon:
            response += f"\n⏰ Expiring Soon ({len(stats.expiring_soon)}):\n"
            for item in stats.expiring_soon[:5]:
                response += f"  - {item.name}: {item.expiry_date}\n"
        
        return LLMResponse(response=response)
    
    def _handle_update_item(self, text: str) -> LLMResponse:
        """Handle update item intent"""
        return LLMResponse(
            response="Update functionality is available through the web interface. Please use the edit button next to any item.",
            suggestions=["Search for the item first", "List all items to find what to update"]
        )
    
    def _handle_shopping_list(self, text: str) -> LLMResponse:
        """Handle shopping list intent"""
        # Get low stock items as shopping suggestions
        stats = self.db.get_inventory_stats()
        
        if stats.low_stock_items:
            items_text = "\n".join([f"- {item.name} ({item.quantity} {item.unit.value})" for item in stats.low_stock_items])
            return LLMResponse(
                response=f"🛒 Suggested Shopping List (Low Stock Items):\n\n{items_text}",
                items_affected=stats.low_stock_items,
                suggestions=["Add these items to cart", "Create a new shopping list"]
            )
        
        return LLMResponse(
            response="No items are running low. Your inventory looks good!",
            suggestions=["Check expiring items", "View full inventory"]
        )
    
    def _handle_expiry_check(self) -> LLMResponse:
        """Handle expiry check intent"""
        stats = self.db.get_inventory_stats()
        
        if stats.expiring_soon:
            items_text = "\n".join([f"- {item.name}: expires {item.expiry_date}" for item in stats.expiring_soon])
            return LLMResponse(
                response=f"⏰ Items Expiring Soon:\n\n{items_text}",
                items_affected=stats.expiring_soon,
                suggestions=["Use these items soon", "Update expiry dates if needed"]
            )
        
        return LLMResponse(response="No items are expiring soon. Great job managing your inventory!")
    
    def _handle_low_stock(self) -> LLMResponse:
        """Handle low stock intent"""
        return self._handle_shopping_list("")
    
    def _handle_general_query(self, text: str, context: Optional[str]) -> LLMResponse:
        """Handle general queries with helpful responses"""
        help_text = """🤖 I can help you manage your grocery inventory! Here are some things you can ask:

**Add Items:**
- "Add 2 kg rice"
- "Buy 6 eggs"
- "Get 1 liter milk"

**View Inventory:**
- "Show all items"
- "What do I have?"
- "List my inventory"

**Search:**
- "Do I have milk?"
- "Find eggs"
- "Search for rice"

**Statistics:**
- "Show stats"
- "Inventory summary"
- "How much is my inventory worth?"

**Shopping List:**
- "What's on my shopping list?"
- "What do I need to buy?"
- "Show low stock items"

**Expiry Management:**
- "What's expiring soon?"
- "Check expiry dates"

What would you like to do?"""
        
        return LLMResponse(
            response=help_text,
            suggestions=["Add an item", "View inventory", "Check stats"]
        )
    
    def get_smart_suggestions(self) -> List[str]:
        """Get smart suggestions based on current inventory state"""
        stats = self.db.get_inventory_stats()
        suggestions = []
        
        if stats.low_stock_items:
            suggestions.append(f"Restock {stats.low_stock_items[0].name} (running low)")
        
        if stats.expiring_soon:
            suggestions.append(f"Use {stats.expiring_soon[0].name} before it expires")
        
        if stats.total_items == 0:
            suggestions.extend(["Add milk", "Add bread", "Add eggs"])
        else:
            suggestions.append("Add new item")
        
        return suggestions[:3]
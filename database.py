"""
Database operations for the Grocery Management System
"""
import sqlite3
import json
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
from models import GroceryItem, ShoppingList, Category, Unit, InventoryStats


class Database:
    """SQLite database manager for grocery items"""
    
    def __init__(self, db_path: str = "grocery.db"):
        self.db_path = db_path
        self.init_database()
    
    def get_connection(self):
        """Get database connection with row factory"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def init_database(self):
        """Initialize database tables"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Create grocery items table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS grocery_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    unit TEXT NOT NULL,
                    price REAL,
                    expiry_date TEXT,
                    notes TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    is_in_cart INTEGER DEFAULT 0
                )
            """)
            
            # Create shopping lists table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS shopping_lists (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    is_active INTEGER DEFAULT 1
                )
            """)
            
            # Create shopping list items junction table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS shopping_list_items (
                    list_id INTEGER,
                    item_id INTEGER,
                    FOREIGN KEY (list_id) REFERENCES shopping_lists(id),
                    FOREIGN KEY (item_id) REFERENCES grocery_items(id),
                    PRIMARY KEY (list_id, item_id)
                )
            """)
            
            conn.commit()
    
    def row_to_item(self, row: sqlite3.Row) -> GroceryItem:
        """Convert database row to GroceryItem"""
        return GroceryItem(
            id=row['id'],
            name=row['name'],
            category=Category(row['category']),
            quantity=row['quantity'],
            unit=Unit(row['unit']),
            price=row['price'],
            expiry_date=row['expiry_date'],
            notes=row['notes'],
            created_at=row['created_at'],
            updated_at=row['updated_at'],
            is_in_cart=bool(row['is_in_cart'])
        )
    
    # CRUD Operations for Grocery Items
    
    def create_item(self, item: GroceryItem) -> GroceryItem:
        """Create a new grocery item"""
        now = datetime.now().isoformat()
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO grocery_items 
                (name, category, quantity, unit, price, expiry_date, notes, created_at, updated_at, is_in_cart)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                item.name, item.category.value, item.quantity, item.unit.value,
                item.price, item.expiry_date, item.notes, now, now, int(item.is_in_cart)
            ))
            
            item.id = cursor.lastrowid
            item.created_at = now
            item.updated_at = now
            conn.commit()
            
        return item
    
    def get_item(self, item_id: int) -> Optional[GroceryItem]:
        """Get a grocery item by ID"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM grocery_items WHERE id = ?", (item_id,))
            row = cursor.fetchone()
            
            if row:
                return self.row_to_item(row)
            return None
    
    def get_all_items(self, category: Optional[str] = None, in_cart: Optional[bool] = None) -> List[GroceryItem]:
        """Get all grocery items with optional filtering"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            query = "SELECT * FROM grocery_items WHERE 1=1"
            params = []
            
            if category:
                query += " AND category = ?"
                params.append(category)
            
            if in_cart is not None:
                query += " AND is_in_cart = ?"
                params.append(int(in_cart))
            
            query += " ORDER BY created_at DESC"
            
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            return [self.row_to_item(row) for row in rows]
    
    def update_item(self, item_id: int, item: GroceryItem) -> Optional[GroceryItem]:
        """Update a grocery item"""
        now = datetime.now().isoformat()
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE grocery_items 
                SET name = ?, category = ?, quantity = ?, unit = ?, 
                    price = ?, expiry_date = ?, notes = ?, updated_at = ?, is_in_cart = ?
                WHERE id = ?
            """, (
                item.name, item.category.value, item.quantity, item.unit.value,
                item.price, item.expiry_date, item.notes, now, int(item.is_in_cart), item_id
            ))
            
            if cursor.rowcount > 0:
                conn.commit()
                return self.get_item(item_id)
            return None
    
    def delete_item(self, item_id: int) -> bool:
        """Delete a grocery item"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM grocery_items WHERE id = ?", (item_id,))
            deleted = cursor.rowcount > 0
            conn.commit()
            return deleted
    
    def search_items(self, query: str) -> List[GroceryItem]:
        """Search grocery items by name or notes"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM grocery_items 
                WHERE name LIKE ? OR notes LIKE ?
                ORDER BY name
            """, (f"%{query}%", f"%{query}%"))
            
            rows = cursor.fetchall()
            return [self.row_to_item(row) for row in rows]
    
    def get_inventory_stats(self) -> InventoryStats:
        """Get inventory statistics"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Total items and value
            cursor.execute("""
                SELECT COUNT(*), COALESCE(SUM(price * quantity), 0) 
                FROM grocery_items
            """)
            total_items, total_value = cursor.fetchone()
            
            # Items by category
            cursor.execute("""
                SELECT category, COUNT(*) as count 
                FROM grocery_items 
                GROUP BY category
            """)
            items_by_category = {row['category']: row['count'] for row in cursor.fetchall()}
            
            # Low stock items (quantity < 2)
            cursor.execute("""
                SELECT * FROM grocery_items 
                WHERE quantity < 2
                ORDER BY quantity ASC
            """)
            low_stock = [self.row_to_item(row) for row in cursor.fetchall()]
            
            # Expiring soon (within 7 days)
            soon = (datetime.now() + timedelta(days=7)).isoformat()
            cursor.execute("""
                SELECT * FROM grocery_items 
                WHERE expiry_date IS NOT NULL AND expiry_date <= ?
                ORDER BY expiry_date ASC
            """, (soon,))
            expiring_soon = [self.row_to_item(row) for row in cursor.fetchall()]
            
            return InventoryStats(
                total_items=total_items,
                total_value=total_value,
                items_by_category=items_by_category,
                low_stock_items=low_stock,
                expiring_soon=expiring_soon
            )
    
    # Shopping List Operations
    
    def create_shopping_list(self, name: str) -> ShoppingList:
        """Create a new shopping list"""
        now = datetime.now().isoformat()
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO shopping_lists (name, created_at, is_active)
                VALUES (?, ?, 1)
            """, (name, now))
            
            list_id = cursor.lastrowid
            conn.commit()
            
            return ShoppingList(
                id=list_id,
                name=name,
                created_at=now,
                is_active=True
            )
    
    def add_to_shopping_list(self, list_id: int, item_id: int):
        """Add item to shopping list"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR IGNORE INTO shopping_list_items (list_id, item_id)
                VALUES (?, ?)
            """, (list_id, item_id))
            conn.commit()
    
    def get_shopping_list(self, list_id: int) -> Optional[ShoppingList]:
        """Get shopping list with items"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Get list info
            cursor.execute("SELECT * FROM shopping_lists WHERE id = ?", (list_id,))
            row = cursor.fetchone()
            
            if not row:
                return None
            
            # Get items in list
            cursor.execute("""
                SELECT i.* FROM grocery_items i
                JOIN shopping_list_items sli ON i.id = sli.item_id
                WHERE sli.list_id = ?
            """, (list_id,))
            
            items = [self.row_to_item(item_row) for item_row in cursor.fetchall()]
            
            return ShoppingList(
                id=row['id'],
                name=row['name'],
                items=items,
                created_at=row['created_at'],
                is_active=bool(row['is_active'])
            )
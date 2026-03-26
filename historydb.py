import mysql.connector
import os
from dotenv import load_dotenv

load_dotenv()
# Returns a new MySQL connection using credentials from .env


def get_connection():
    """
    Returns a new MySQL connection using credentials from .env.
    BUG FIX 1: was `mysql.connector(...)` which is wrong — connector is a module,
    not callable. The correct function is mysql.connector.connect(...)
    """
    return mysql.connector.connect(
        host = os.getenv("DB_HOST"),
        user = os.getenv("DB_USER"),
        password = os.getenv("DB_PASSWORD"),
        database = os.getenv("DB_NAME")
    )

def save_chat(user_query, bot_response, document_name):
    """
    Saves a chat interaction to the database.
    Wrapped in try/finally to ensure connection is always closed,
    even if the INSERT fails.
    """    
    conn = get_connection()
    cursor = conn.cursor()

    try:
        query = """
        INSERT INTO chat_history (user_query, bot_response, document_name) VALUES(%s, %s, %s)
        """
        cursor.execute(query, (user_query, bot_response, document_name))
        
        conn.commit()
        print("Data Inserted Successfully!")
    except Exception as e:
        print(f"Error saving chat: {e}")
        conn.rollback()
    
    finally:
        cursor.close()   # BUG FIX 3: cursor was never closed before conn.close()
        conn.close()


def get_chat_history():
    conn = get_connection()
     
    # BUG FIX 4: cursor() takes no SQL string argument.
    # The SQL must be passed to cursor.execute(), not cursor() itself
    cursor = conn.cursor()

    try:
        cursor.execute("SELECT * FROM chat_history ORDER BY created_at DESC")
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
# Convert tuples to dicts so JSON response has named fields
        return [dict(zip(columns, row)) for row in rows]
    except Exception as e: 
        print(f"Error fetching chat histor: {e}")
        return []
    
    finally:
        cursor.close()
        conn.close()

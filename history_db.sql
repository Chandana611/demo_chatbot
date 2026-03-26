create database demo_chatbot_hr;

use demo_chatbot_hr;

CREATE TABLE chat_history (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_query TEXT,
    bot_response TEXT,
    document_name VARCHAR(255),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

select * from chat_history;
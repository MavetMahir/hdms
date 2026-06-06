import requests
import json
from pydantic import BaseModel, Field
from typing import Optional, List, Union

class Pipeline:
    class Valves(BaseModel):
        hdms_url: str = Field(
            default="http://hdms:8081/api/query",
            description="The URL of the HDMS API retrieval endpoint"
        )

    def __init__(self):
        self.valves = self.Valves()

    async def inlet(self, body: dict, __user__: Optional[dict] = None) -> dict:
        messages = body.get("messages", [])
        if not messages:
            return body

        user_message = messages[-1].get("content", "")
        print(f"HDMS Pipeline: Processing query: {user_message}")
        
        try:
            # Query HDMS ONLY for relevant memories
            response = requests.post(
                self.valves.hdms_url,
                json={"message": user_message},
                timeout=5
            )
            
            if response.status_code == 200:
                hdms_data = response.json()
                memory_context = hdms_data.get("response", "")
                
                if memory_context and "[Retrieved memories]" in memory_context:
                    print(f"HDMS Pipeline: Found relevant memories. Injecting context.")
                    body["messages"][-1]["content"] = f"{memory_context}\n\n{user_message}"
                else:
                    print("HDMS Pipeline: No relevant memories found.")
            else:
                print(f"HDMS Pipeline API Error: Status {response.status_code}")
            
        except Exception as e:
            print(f"HDMS Pipeline Exception: {e}")
            
        return body

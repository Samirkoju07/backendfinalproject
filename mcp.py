from fastapi import FastAPI
from functools import wraps

# Fake decorator (you can enhance it later)
def McpServerTool(name: str, description: str):
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            return await func(*args, **kwargs)
        wrapper._tool_metadata = {
            "name": name,
            "description": description,
        }
        return wrapper
    return decorator

# Fake class decorator (can be used to register tools, etc.)
def McpServerToolType(cls):
    return cls

# Create FastAPI app with registered tools
def create_app(handlers):
    app = FastAPI()

    for handler_class in handlers:
        instance = handler_class()
        for attr_name in dir(instance):
            attr = getattr(instance, attr_name)
            if hasattr(attr, "_tool_metadata"):
                route_path = f"/{attr._tool_metadata['name']}"
                app.post(route_path)(attr)

    return app

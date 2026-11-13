from langchain_core.tools import StructuredTool

from app.tools import functions as f

TOOLS = [
    StructuredTool.from_function(f.list_chapters),
    StructuredTool.from_function(f.search_course),
    StructuredTool.from_function(f.generate_quiz),
]
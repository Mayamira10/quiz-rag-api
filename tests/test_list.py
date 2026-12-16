import asyncio
import time

from app.tools.mcp_server import mcp

t = time.time()
r = asyncio.run(mcp.call_tool("list_chapters", {}))
print(r)
print("durée", time.time() - t)
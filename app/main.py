#is the application entry point. It creates the FastAPI application, enables browser cross-origin requests, registers the upload and search routers, adds the /ask endpoint, and provides a basic health/root endpoint.
from fastapi import FastAPI#Imports FastAPI’s main application class.Where: At the start of app/main.py.Why: It is needed to create and configure the API application.
from fastapi.middleware.cors import CORSMiddleware#Imports FastAPI’s CORS middleware.Where: Alongside the FastAPI import.Why: It controls which external websites are allowed to call the API.

from app.routes import upload, search#Imports the upload and search route modules.Where: From the application’s app/routes package.Why: Their routers and handlers are registered with the main application.

app = FastAPI(title="AI Document Search API")#Creates the main FastAPI application instance.Where: At module level.Why: It defines the application served by the ASGI server and sets its displayed title to AI Document Search API.

origins = ["http://localhost:3000"]#Defines the allowed browser origin.Where: After application creation.Why: Only a frontend running on http://localhost:3000 is permitted to make browser cross-origin API requests.
app.add_middleware(#Starts registration of an application middleware.Where: On the app object.Why: Middleware executes around incoming requests and outgoing responses. It is used here to configure CORS.
    CORSMiddleware,#Specifies FastAPI’s CORS middleware implementation.Where: Inside add_middleware.Why: It handles browser origin validation and CORS response headers.
    allow_origins=origins,#Configures the allowed origins.Where: In the CORS middleware options.Why: It uses the previously defined localhost:3000 origin.
    allow_methods=["*"],#Configures the allowed origins.Where: In the CORS middleware options.Why: It uses the previously defined localhost:3000 origin.
    allow_headers=["*"],#Allows every request header.Where: In the CORS middleware options.Why: Frontend requests can include headers such as Authorization or Content-Type.
)

app.include_router(upload.router, prefix="/upload", tags=["Upload"])#Adds the upload route module to the application.Where: After CORS setup.Why: Its endpoint becomes available under /upload, and the OpenAPI UI groups it under Upload.
app.include_router(search.router, prefix="/search", tags=["Search"])#Adds the search route module to the application.Where: After the upload router.Why: Its endpoints become available under /search and appear under Search in the API documentation.
app.add_api_route("/ask", search.ask, methods=["POST"], response_model=search.QueryResponse)#Registers search.ask as a direct POST API route.Where: On the main app object.Why: It provides /ask, validates the response as search.QueryResponse, and maps the request to the search handler.


@app.get("/")#Registers root as a GET endpoint.Where: Immediately above the root function.Why: Requests to / will execute root and receive a JSON health/status message.
def root():#Defines the root endpoint function.Where: Under the route decorator.Why: It handles simple GET requests for the aapln root.
    return {"message": "AI document Search API running"}#Returns a Python dictionary.Where: At the end of root.Why: FastAPI converts the dictionary into a JSON response confirming that the API is running.

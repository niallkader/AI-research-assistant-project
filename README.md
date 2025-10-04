# AI Research Assistant
This is a project that I completed for the Applied Generative AI Specialization program at the University of Michigan. The project required us to create an agentic chatbot that uses LangGraph to define a workflow for doing research.

Once you enter a description of your research topic, the agent will determine whether to use a tool for gathering related news articles, or a tool for gathering information from the web. It will then generate a conversational response based on the information it collects from the tools.

The project uses Streamlit for the user interface.

### To run the project
Make sure that you have Python 3.12 installed, and that it's added to your PATH

Create an **.env** file and add the following variables (with your own api keys):
- OPENAI_API_KEY
- NEWS_API_KEY

To run the program (on Windows):
```md
venv312\Scripts\activate
pip install -r requirements.txt
streamlit run ./main.py
```

### Project setup notes (setting up the virtual environment):
First, cd into the project folder and run this command to create the virtual environment using Python 3.12: 
```md
py -3.12 -m venv venv312
```
Activate the environment
```md
venv312\Scripts\activate
```
Install the dependencies
```md
pip install streamlit typing-extensions pydantic openai python-dotenv langgraph langchain-community requests duckduckgo-search ddgs
```
To capture the dependencies in a requirements file:
```md
pip freeze > requirements.txt
```
So in the future you can install the dependencies like so:
```md
pip install -r requirements.txt
```




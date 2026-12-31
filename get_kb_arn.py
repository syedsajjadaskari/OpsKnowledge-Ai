import boto3
from dotenv import load_dotenv
import os

load_dotenv()

client = boto3.client('bedrock-agent', region_name=os.getenv('AWS_REGION'))

response = client.get_knowledge_base(
    knowledgeBaseId = os.getenv('KNOWLEDGE_BASE_ID')
)

print(response["knowledgeBase"]["knowledgeBaseArn"])
import boto3
import os
from dotenv import load_dotenv

load_dotenv()
client = boto3.client('bedrock', region_name=os.getenv('AWS_REGION'))

response = client.get_inference_profile(
    inferenceProfileIdentifier = "apac.amazon.nova-lite-v1:0"
)
print(response["inferenceProfileArn"])
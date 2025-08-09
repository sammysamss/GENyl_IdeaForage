from langchain.llms import Ollama
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from typing import Dict, Any, List
import logging

from prompts.description_prompt import get_description_prompt

logger = logging.getLogger(__name__)

class DescriptionChain:
    def __init__(self, vector_store, model_name: str = "llama3.2"):
        """
        Initialize the Description Chain with Ollama LLM and vector store
        
        Args:
            vector_store: VectorStore instance for RAG
            model_name: Ollama model name
        """
        self.vector_store = vector_store
        self.llm = Ollama(model=model_name, temperature=0.7)
        self.prompt_template = get_description_prompt()
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt_template)
    
    def generate(self, input_text: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Generate project description using RAG and LLM
        
        Args:
            input_text: User input for the description
            context: Additional context from other sections
            
        Returns:
            Dictionary containing generated content and metadata
        """
        try:
            # Retrieve relevant context from vector store
            relevant_docs = self._get_relevant_context(input_text)
            
            # Prepare input variables for the prompt
            prompt_inputs = {
                "input_text": input_text,
                "relevant_examples": self._format_relevant_examples(relevant_docs),
                "context": self._format_context(context) if context else "",
                "company_name": "Tata Motors"
            }
            
            # Generate description using the chain
            result = self.chain.run(**prompt_inputs)
            
            # Clean and format the result
            formatted_result = self._clean_and_format_result(result)
            
            return {
                "content": formatted_result,
                "retrieval_context": [doc.page_content[:200] + "..." for doc in relevant_docs],
                "metadata": {
                    "section": "description",
                    "input_length": len(input_text),
                    "output_length": len(formatted_result),
                    "relevant_docs_count": len(relevant_docs)
                }
            }
            
        except Exception as e:
            logger.error(f"Error generating description: {e}")
            return {
                "content": self._get_fallback_description(input_text),
                "retrieval_context": [],
                "metadata": {"error": str(e)}
            }
    
    def _get_relevant_context(self, query: str, k: int = 3) -> List:
        """Retrieve relevant documents for the description"""
        try:
            # Search for description-specific content
            description_docs = self.vector_store.similarity_search(
                query, k=k, filter_metadata={"section": "description"}
            )
            
            # If not enough description-specific docs, get general relevant docs
            if len(description_docs) < k:
                additional_docs = self.vector_store.similarity_search(query, k=k-len(description_docs))
                description_docs.extend(additional_docs)
            
            return description_docs[:k]
            
        except Exception as e:
            logger.error(f"Error retrieving relevant context: {e}")
            return []
    
    def _format_relevant_examples(self, docs: List) -> str:
        """Format retrieved documents as examples for the prompt"""
        if not docs:
            return "No specific examples found. Generate based on best practices."
        
        examples = []
        for i, doc in enumerate(docs, 1):
            content = doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content
            examples.append(f"Example {i}:\n{content}")
        
        return "\n\n".join(examples)
    
    def _format_context(self, context: Dict[str, Any]) -> str:
        """Format additional context from other sections"""
        if not context:
            return ""
        
        context_parts = []
        for key, value in context.items():
            if value and key != "description":  # Avoid circular reference
                context_parts.append(f"{key.replace('_', ' ').title()}: {str(value)[:200]}...")
        
        return "\n".join(context_parts) if context_parts else ""
    
    def _clean_and_format_result(self, result: str) -> str:
        """Clean and format the generated result"""
        # Remove any unwanted prefixes or suffixes
        result = result.strip()
        
        # Remove common AI response prefixes
        prefixes_to_remove = [
            "Here's a professional project description:",
            "Project Description:",
            "Description:",
            "Here is the description:",
            "Based on the input, here's a description:"
        ]
        
        for prefix in prefixes_to_remove:
            if result.startswith(prefix):
                result = result[len(prefix):].strip()
        
        # Ensure proper capitalization and formatting
        if result and not result[0].isupper():
            result = result[0].upper() + result[1:]
        
        # Remove excessive newlines
        result = "\n".join(line.strip() for line in result.split("\n") if line.strip())
        
        return result
    
    def _get_fallback_description(self, input_text: str) -> str:
        """Provide a fallback description if generation fails"""
        return f"""
Project Description: {input_text}

Tata Motors is committed to implementing this strategic initiative to enhance operational efficiency, drive innovation, and maintain competitive advantage in the automotive industry. This project aligns with our vision of sustainable mobility solutions and technological excellence.

The initiative will leverage cutting-edge technologies and best practices to deliver measurable business value while ensuring minimal disruption to existing operations. Our experienced team will work closely with stakeholders to ensure successful project delivery within the specified timeline and budget.

Key benefits include improved operational efficiency, enhanced customer satisfaction, reduced costs, and strengthened market position. The project will be executed using proven methodologies and industry standards to ensure quality and reliability.
        """.strip()
    
    def regenerate(self, input_text: str, context: Dict[str, Any] = None, style: str = "professional") -> Dict[str, Any]:
        """
        Regenerate description with different parameters
        
        Args:
            input_text: User input for the description
            context: Additional context from other sections
            style: Generation style (professional, technical, executive)
            
        Returns:
            Dictionary containing regenerated content and metadata
        """
        # Modify temperature based on style
        temp_map = {"professional": 0.7, "technical": 0.5, "executive": 0.8, "creative": 0.9}
        self.llm.temperature = temp_map.get(style, 0.7)
        
        # Add style instruction to context
        if context is None:
            context = {}
        context["style"] = f"Generate in a {style} tone and style"
        
        return self.generate(input_text, context)
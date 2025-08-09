from langchain.llms import Ollama
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from typing import Dict, Any, List
import logging

from prompts.deliverables_prompt import get_deliverables_prompt

logger = logging.getLogger(__name__)

class DeliverablesChain:
    def __init__(self, vector_store, model_name: str = "llama3.2"):
        """
        Initialize the Deliverables Chain with Ollama LLM and vector store
        
        Args:
            vector_store: VectorStore instance for RAG
            model_name: Ollama model name
        """
        self.vector_store = vector_store
        self.llm = Ollama(model=model_name, temperature=0.6)
        self.prompt_template = get_deliverables_prompt()
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt_template)
    
    def generate(self, input_text: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Generate project deliverables using RAG and LLM
        
        Args:
            input_text: User input for the deliverables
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
            
            # Generate deliverables using the chain
            result = self.chain.run(**prompt_inputs)
            
            # Clean and format the result
            formatted_result = self._clean_and_format_result(result)
            
            return {
                "content": formatted_result,
                "retrieval_context": [doc.page_content[:200] + "..." for doc in relevant_docs],
                "metadata": {
                    "section": "deliverables",
                    "input_length": len(input_text),
                    "output_length": len(formatted_result),
                    "relevant_docs_count": len(relevant_docs)
                }
            }
            
        except Exception as e:
            logger.error(f"Error generating deliverables: {e}")
            return {
                "content": self._get_fallback_deliverables(input_text),
                "retrieval_context": [],
                "metadata": {"error": str(e)}
            }
    
    def _get_relevant_context(self, query: str, k: int = 3) -> List:
        """Retrieve relevant documents for deliverables"""
        try:
            # Search for deliverables-specific content
            deliverables_docs = self.vector_store.similarity_search(
                query, k=k, filter_metadata={"section": "deliverables"}
            )
            
            # If not enough deliverables-specific docs, get general relevant docs
            if len(deliverables_docs) < k:
                additional_docs = self.vector_store.similarity_search(query, k=k-len(deliverables_docs))
                deliverables_docs.extend(additional_docs)
            
            return deliverables_docs[:k]
            
        except Exception as e:
            logger.error(f"Error retrieving relevant context: {e}")
            return []
    
    def _format_relevant_examples(self, docs: List) -> str:
        """Format retrieved documents as examples for the prompt"""
        if not docs:
            return "No specific examples found. Generate based on best practices."
        
        examples = []
        for i, doc in enumerate(docs, 1):
            content = doc.page_content[:600] + "..." if len(doc.page_content) > 600 else doc.page_content
            examples.append(f"Example {i}:\n{content}")
        
        return "\n\n".join(examples)
    
    def _format_context(self, context: Dict[str, Any]) -> str:
        """Format additional context from other sections"""
        if not context:
            return ""
        
        context_parts = []
        for key, value in context.items():
            if value and key != "deliverables":  # Avoid circular reference
                context_parts.append(f"{key.replace('_', ' ').title()}: {str(value)[:200]}...")
        
        return "\n".join(context_parts) if context_parts else ""
    
    def _clean_and_format_result(self, result: str) -> str:
        """Clean and format the generated result"""
        # Remove any unwanted prefixes or suffixes
        result = result.strip()
        
        # Remove common AI response prefixes
        prefixes_to_remove = [
            "Here are the project deliverables:",
            "Project Deliverables:",
            "Deliverables:",
            "Here is the deliverables list:",
            "Based on the requirements, here are the deliverables:"
        ]
        
        for prefix in prefixes_to_remove:
            if result.startswith(prefix):
                result = result[len(prefix):].strip()
        
        # Ensure proper formatting for lists and sections
        lines = result.split('\n')
        formatted_lines = []
        
        for line in lines:
            line = line.strip()
            if line:
                # Ensure numbered sections are properly formatted
                if line[0].isdigit() and '.' in line[:5]:
                    formatted_lines.append(line)
                # Ensure bullet points are properly formatted
                elif line.startswith(('-', '*', '•')):
                    formatted_lines.append(f"   {line}")
                else:
                    formatted_lines.append(line)
        
        return '\n'.join(formatted_lines)
    
    def _get_fallback_deliverables(self, input_text: str) -> str:
        """Provide fallback deliverables if generation fails"""
        return f"""
Project Deliverables: {input_text}

1. Technical Components
   - Hardware implementation and installation
   - Software development and customization
   - System integration and testing
   - Performance optimization and tuning

2. Documentation and Training
   - Technical documentation and user manuals
   - Training materials and certification programs
   - Best practices guides and procedures
   - Maintenance and support documentation

3. Implementation Services
   - Project management and coordination
   - Installation and deployment services
   - Testing and quality assurance
   - Go-live support and monitoring

4. Performance Metrics
   - System performance benchmarks
   - Key performance indicators (KPIs)
   - Success criteria and acceptance testing
   - Ongoing monitoring and reporting tools

5. Support and Maintenance
   - Technical support and helpdesk services
   - Regular maintenance and updates
   - Performance monitoring and optimization
   - Issue resolution and escalation procedures
        """.strip()
    
    def get_deliverable_categories(self) -> Dict[str, List[str]]:
        """Get standard deliverable categories for different project types"""
        return {
            "technical": [
                "Hardware Components",
                "Software Development",
                "System Integration",
                "Testing and Validation",
                "Performance Optimization"
            ],
            "documentation": [
                "Technical Documentation",
                "User Manuals and Guides",
                "Training Materials",
                "Process Documentation",
                "Compliance Documentation"
            ],
            "services": [
                "Implementation Services",
                "Training and Certification",
                "Support and Maintenance",
                "Consulting and Advisory",
                "Project Management"
            ],
            "analytics": [
                "Performance Metrics",
                "Reporting Dashboards",
                "Analytics Tools",
                "Monitoring Systems",
                "KPI Tracking"
            ]
        }
    
    def generate_structured_deliverables(self, input_text: str, categories: List[str] = None) -> Dict[str, Any]:
        """
        Generate deliverables organized by specific categories
        
        Args:
            input_text: User input for deliverables
            categories: List of categories to focus on
            
        Returns:
            Dictionary with structured deliverables by category
        """
        if categories is None:
            categories = ["technical", "documentation", "services"]
        
        # Modify the prompt to focus on specific categories
        context = {"categories": categories, "structured": True}
        return self.generate(input_text, context)
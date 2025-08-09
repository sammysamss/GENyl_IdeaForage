from langchain.llms import Ollama
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from typing import Dict, Any, List
import logging

from prompts.scope_prompt import get_scope_prompt

logger = logging.getLogger(__name__)

class ScopeChain:
    def __init__(self, vector_store, model_name: str = "llama3.2"):
        """
        Initialize the Scope Chain with Ollama LLM and vector store
        
        Args:
            vector_store: VectorStore instance for RAG
            model_name: Ollama model name
        """
        self.vector_store = vector_store
        self.llm = Ollama(model=model_name, temperature=0.3)  # Very low temperature for precise scope definition
        self.prompt_template = get_scope_prompt()
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt_template)
    
    def generate(self, input_text: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Generate project scope of work using RAG and LLM
        
        Args:
            input_text: User input for the scope of work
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
            
            # Generate scope using the chain
            result = self.chain.run(**prompt_inputs)
            
            # Clean and format the result
            formatted_result = self._clean_and_format_result(result)
            
            # Extract scope metadata
            scope_metadata = self._extract_scope_metadata(formatted_result)
            
            return {
                "content": formatted_result,
                "retrieval_context": [doc.page_content[:200] + "..." for doc in relevant_docs],
                "metadata": {
                    "section": "scope",
                    "input_length": len(input_text),
                    "output_length": len(formatted_result),
                    "relevant_docs_count": len(relevant_docs),
                    **scope_metadata
                }
            }
            
        except Exception as e:
            logger.error(f"Error generating scope of work: {e}")
            return {
                "content": self._get_fallback_scope(input_text),
                "retrieval_context": [],
                "metadata": {"error": str(e)}
            }
    
    def _get_relevant_context(self, query: str, k: int = 3) -> List:
        """Retrieve relevant documents for scope of work"""
        try:
            # Search for scope-specific content
            scope_docs = self.vector_store.similarity_search(
                query, k=k, filter_metadata={"section": "scope"}
            )
            
            # If not enough scope-specific docs, get general relevant docs
            if len(scope_docs) < k:
                additional_docs = self.vector_store.similarity_search(query, k=k-len(scope_docs))
                scope_docs.extend(additional_docs)
            
            return scope_docs[:k]
            
        except Exception as e:
            logger.error(f"Error retrieving relevant context: {e}")
            return []
    
    def _format_relevant_examples(self, docs: List) -> str:
        """Format retrieved documents as examples for the prompt"""
        if not docs:
            return "No specific scope examples found. Generate based on best practices."
        
        examples = []
        for i, doc in enumerate(docs, 1):
            content = doc.page_content[:700] + "..." if len(doc.page_content) > 700 else doc.page_content
            examples.append(f"Scope Example {i}:\n{content}")
        
        return "\n\n".join(examples)
    
    def _format_context(self, context: Dict[str, Any]) -> str:
        """Format additional context from other sections"""
        if not context:
            return ""
        
        context_parts = []
        for key, value in context.items():
            if value and key != "scope_of_work":  # Avoid circular reference
                context_parts.append(f"{key.replace('_', ' ').title()}: {str(value)[:200]}...")
        
        return "\n".join(context_parts) if context_parts else ""
    
    def _clean_and_format_result(self, result: str) -> str:
        """Clean and format the generated result"""
        # Remove any unwanted prefixes or suffixes
        result = result.strip()
        
        # Remove common AI response prefixes
        prefixes_to_remove = [
            "Here's the scope of work:",
            "Scope of Work:",
            "Project Scope:",
            "Here is the scope definition:",
            "Based on the requirements, here's the scope:"
        ]
        
        for prefix in prefixes_to_remove:
            if result.startswith(prefix):
                result = result[len(prefix):].strip()
        
        # Ensure proper formatting for scope sections
        lines = result.split('\n')
        formatted_lines = []
        
        for line in lines:
            line = line.strip()
            if line:
                # Format main section headers
                if line.endswith(':') and not line.startswith(('-', '*', '•')):
                    formatted_lines.append(f"\n{line}")
                # Format bullet points with proper indentation
                elif line.startswith(('-', '*', '•')):
                    formatted_lines.append(f"   {line}")
                else:
                    formatted_lines.append(line)
        
        return '\n'.join(formatted_lines).strip()
    
    def _extract_scope_metadata(self, scope_content: str) -> Dict[str, Any]:
        """Extract metadata from scope content"""
        metadata = {}
        
        # Check for key scope sections
        scope_sections = {
            'in_scope': ['in scope', 'included', 'within scope'],
            'out_of_scope': ['out of scope', 'excluded', 'not included'],
            'assumptions': ['assumptions', 'assume', 'assuming'],
            'dependencies': ['dependencies', 'dependent', 'requires'],
            'constraints': ['constraints', 'limitations', 'restrictions'],
            'acceptance_criteria': ['acceptance', 'criteria', 'definition of done']
        }
        
        content_lower = scope_content.lower()
        for section, keywords in scope_sections.items():
            if any(keyword in content_lower for keyword in keywords):
                metadata[f'includes_{section}'] = True
        
        # Count scope items (rough estimate)
        in_scope_count = content_lower.count('in scope') + content_lower.count('included')
        out_scope_count = content_lower.count('out of scope') + content_lower.count('excluded')
        
        if in_scope_count > 0:
            metadata['in_scope_items_mentioned'] = in_scope_count
        if out_scope_count > 0:
            metadata['out_scope_items_mentioned'] = out_scope_count
        
        # Check for completeness indicators
        completeness_indicators = ['comprehensive', 'detailed', 'specific', 'clear']
        metadata['completeness_score'] = sum(1 for indicator in completeness_indicators 
                                           if indicator in content_lower)
        
        return metadata
    
    def _get_fallback_scope(self, input_text: str) -> str:
        """Provide fallback scope if generation fails"""
        return f"""
Scope of Work: {input_text}

In Scope:
   - Complete project planning and management
   - System design and architecture development
   - Implementation and deployment of all specified components
   - Integration with existing Tata Motors systems
   - Comprehensive testing and quality assurance
   - User training and knowledge transfer
   - Documentation and technical manuals
   - Go-live support and initial stabilization
   - Performance monitoring and optimization
   - Compliance with industry standards and regulations

Out of Scope:
   - Modifications to existing legacy systems beyond integration points
   - Hardware procurement beyond specified requirements
   - Training for personnel outside the designated user groups
   - Customizations not specified in the original requirements
   - Third-party system integrations not explicitly mentioned
   - Data migration from systems older than 5 years
   - Ongoing maintenance beyond the initial support period
   - Infrastructure upgrades not directly related to the project

Key Assumptions:
   - Tata Motors will provide necessary access to systems and personnel
   - Required infrastructure meets minimum specifications
   - Key stakeholders will be available for regular project reviews
   - Existing network infrastructure can support new requirements
   - All necessary approvals and permits will be obtained by the client
   - Project team will have access to appropriate development environments

Critical Dependencies:
   - Completion of prerequisite infrastructure upgrades
   - Availability of dedicated project resources
   - Timely decision-making and approval processes
   - Coordination with other concurrent projects
   - Vendor cooperation and support availability

Success Criteria:
   - All deliverables meet specified quality standards
   - System performance meets or exceeds requirements
   - User acceptance testing successfully completed
   - Knowledge transfer completed and validated
   - Project delivered within agreed timeline and budget
        """.strip()
    
    def validate_scope_completeness(self, scope_content: str) -> Dict[str, Any]:
        """
        Validate the completeness of the scope definition
        
        Args:
            scope_content: Generated scope content
            
        Returns:
            Dictionary with validation results
        """
        validation = {}
        
        # Required scope sections
        required_sections = [
            ('in_scope', ['in scope', 'included']),
            ('out_of_scope', ['out of scope', 'excluded']),
            ('assumptions', ['assumptions', 'assume']),
            ('dependencies', ['dependencies', 'dependent'])
        ]
        
        content_lower = scope_content.lower()
        
        for section_name, keywords in required_sections:
            has_section = any(keyword in content_lower for keyword in keywords)
            validation[f'has_{section_name}'] = has_section
        
        # Calculate completeness score
        total_sections = len(required_sections)
        present_sections = sum(1 for _, keywords in required_sections 
                             if any(keyword in content_lower for keyword in keywords))
        
        validation['completeness_percentage'] = (present_sections / total_sections) * 100
        validation['is_complete'] = validation['completeness_percentage'] >= 75
        
        # Check for scope clarity
        clarity_indicators = ['specific', 'clear', 'detailed', 'measurable']
        clarity_score = sum(1 for indicator in clarity_indicators if indicator in content_lower)
        validation['clarity_score'] = clarity_score
        
        return validation
    
    def identify_scope_risks(self, scope_content: str) -> List[Dict[str, str]]:
        """
        Identify potential scope-related risks
        
        Args:
            scope_content: Generated scope content
            
        Returns:
            List of identified risks with descriptions
        """
        risks = []
        
        content_lower = scope_content.lower()
        
        # Common scope risk patterns
        risk_patterns = [
            {
                'pattern': ['unclear', 'ambiguous', 'undefined'],
                'risk': 'Scope Ambiguity',
                'description': 'Ambiguous scope definition may lead to misunderstandings and scope creep'
            },
            {
                'pattern': ['all', 'everything', 'complete', 'entire'],
                'risk': 'Over-Ambitious Scope',
                'description': 'Scope may be too broad, increasing complexity and delivery risk'
            },
            {
                'pattern': ['depends', 'subject to', 'if available'],
                'risk': 'External Dependencies',
                'description': 'High dependency on external factors may impact delivery'
            },
            {
                'pattern': ['assume', 'expecting', 'should be'],
                'risk': 'Unvalidated Assumptions',
                'description': 'Critical assumptions may not be validated, leading to project risks'
            }
        ]
        
        for risk_pattern in risk_patterns:
            if any(pattern in content_lower for pattern in risk_pattern['pattern']):
                risks.append({
                    'risk_type': risk_pattern['risk'],
                    'description': risk_pattern['description'],
                    'severity': 'medium'  # Default severity
                })
        
        return risks
    
    def generate_acceptance_criteria(self, scope_content: str) -> List[str]:
        """
        Generate acceptance criteria based on scope content
        
        Args:
            scope_content: Generated scope content
            
        Returns:
            List of acceptance criteria
        """
        criteria = []
        
        # Extract deliverables and convert to acceptance criteria
        lines = scope_content.split('\n')
        
        for line in lines:
            line = line.strip()
            if line.startswith('-') or line.startswith('•'):
                item = line[1:].strip()
                if item and not item.lower().startswith('not '):
                    # Convert to acceptance criteria format
                    criteria.append(f"Verify that {item.lower()}")
        
        # Add standard acceptance criteria
        standard_criteria = [
            "All deliverables are completed according to specifications",
            "Quality standards are met and validated",
            "User acceptance testing is successfully completed",
            "Documentation is complete and approved",
            "Training is delivered and effectiveness validated"
        ]
        
        criteria.extend(standard_criteria)
        
        return criteria[:10]  # Limit to top 10 criteria
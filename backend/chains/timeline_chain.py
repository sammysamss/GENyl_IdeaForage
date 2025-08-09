from langchain.llms import Ollama
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from typing import Dict, Any, List
import logging
from datetime import datetime, timedelta

from prompts.timeline_prompt import get_timeline_prompt

logger = logging.getLogger(__name__)

class TimelineChain:
    def __init__(self, vector_store, model_name: str = "llama3.2"):
        """
        Initialize the Timeline Chain with Ollama LLM and vector store
        
        Args:
            vector_store: VectorStore instance for RAG
            model_name: Ollama model name
        """
        self.vector_store = vector_store
        self.llm = Ollama(model=model_name, temperature=0.5)  # Lower temperature for more structured output
        self.prompt_template = get_timeline_prompt()
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt_template)
    
    def generate(self, input_text: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Generate project timeline using RAG and LLM
        
        Args:
            input_text: User input for the timeline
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
                "company_name": "Tata Motors",
                "current_date": datetime.now().strftime("%B %Y")
            }
            
            # Generate timeline using the chain
            result = self.chain.run(**prompt_inputs)
            
            # Clean and format the result
            formatted_result = self._clean_and_format_result(result)
            
            # Extract timeline metadata
            timeline_metadata = self._extract_timeline_metadata(formatted_result)
            
            return {
                "content": formatted_result,
                "retrieval_context": [doc.page_content[:200] + "..." for doc in relevant_docs],
                "metadata": {
                    "section": "timeline",
                    "input_length": len(input_text),
                    "output_length": len(formatted_result),
                    "relevant_docs_count": len(relevant_docs),
                    **timeline_metadata
                }
            }
            
        except Exception as e:
            logger.error(f"Error generating timeline: {e}")
            return {
                "content": self._get_fallback_timeline(input_text),
                "retrieval_context": [],
                "metadata": {"error": str(e)}
            }
    
    def _get_relevant_context(self, query: str, k: int = 3) -> List:
        """Retrieve relevant documents for timeline"""
        try:
            # Search for timeline-specific content
            timeline_docs = self.vector_store.similarity_search(
                query, k=k, filter_metadata={"section": "timeline"}
            )
            
            # If not enough timeline-specific docs, get general relevant docs
            if len(timeline_docs) < k:
                additional_docs = self.vector_store.similarity_search(query, k=k-len(timeline_docs))
                timeline_docs.extend(additional_docs)
            
            return timeline_docs[:k]
            
        except Exception as e:
            logger.error(f"Error retrieving relevant context: {e}")
            return []
    
    def _format_relevant_examples(self, docs: List) -> str:
        """Format retrieved documents as examples for the prompt"""
        if not docs:
            return "No specific timeline examples found. Generate based on best practices."
        
        examples = []
        for i, doc in enumerate(docs, 1):
            content = doc.page_content[:700] + "..." if len(doc.page_content) > 700 else doc.page_content
            examples.append(f"Timeline Example {i}:\n{content}")
        
        return "\n\n".join(examples)
    
    def _format_context(self, context: Dict[str, Any]) -> str:
        """Format additional context from other sections"""
        if not context:
            return ""
        
        context_parts = []
        for key, value in context.items():
            if value and key != "timeline":  # Avoid circular reference
                context_parts.append(f"{key.replace('_', ' ').title()}: {str(value)[:200]}...")
        
        return "\n".join(context_parts) if context_parts else ""
    
    def _clean_and_format_result(self, result: str) -> str:
        """Clean and format the generated result"""
        # Remove any unwanted prefixes or suffixes
        result = result.strip()
        
        # Remove common AI response prefixes
        prefixes_to_remove = [
            "Here's the project timeline:",
            "Project Timeline:",
            "Timeline:",
            "Here is the timeline:",
            "Based on the requirements, here's the timeline:"
        ]
        
        for prefix in prefixes_to_remove:
            if result.startswith(prefix):
                result = result[len(prefix):].strip()
        
        # Ensure proper formatting for phases and milestones
        lines = result.split('\n')
        formatted_lines = []
        
        for line in lines:
            line = line.strip()
            if line:
                # Format phase headers
                if line.lower().startswith('phase') and ':' in line:
                    formatted_lines.append(f"\n{line}")
                # Format sub-items with proper indentation
                elif line.startswith(('-', '*', '•')):
                    formatted_lines.append(f"   {line}")
                else:
                    formatted_lines.append(line)
        
        return '\n'.join(formatted_lines).strip()
    
    def _extract_timeline_metadata(self, timeline_content: str) -> Dict[str, Any]:
        """Extract metadata from timeline content"""
        metadata = {}
        
        # Count phases
        phase_count = timeline_content.lower().count('phase')
        metadata['phase_count'] = phase_count
        
        # Estimate duration (look for month indicators)
        month_indicators = ['month', 'months', 'weeks', 'week']
        duration_estimates = []
        
        for indicator in month_indicators:
            if indicator in timeline_content.lower():
                # Simple heuristic to extract duration
                words = timeline_content.lower().split()
                for i, word in enumerate(words):
                    if indicator in word and i > 0:
                        try:
                            duration = int(words[i-1])
                            duration_estimates.append(duration)
                        except ValueError:
                            continue
        
        if duration_estimates:
            metadata['estimated_duration_months'] = max(duration_estimates)
        
        # Check for key timeline components
        timeline_components = ['milestone', 'deliverable', 'testing', 'deployment', 'training']
        for component in timeline_components:
            if component in timeline_content.lower():
                metadata[f'includes_{component}'] = True
        
        return metadata
    
    def _get_fallback_timeline(self, input_text: str) -> str:
        """Provide fallback timeline if generation fails"""
        return f"""
Project Timeline: {input_text}

Phase 1: Project Initiation and Planning (Months 1-2)
   - Project kickoff and team formation
   - Requirements gathering and analysis
   - Stakeholder alignment and approval
   - Resource allocation and planning
   - Risk assessment and mitigation planning

Phase 2: Design and Development (Months 3-6)
   - Detailed design and architecture
   - Technology selection and procurement
   - Development and configuration
   - Initial testing and validation
   - Progress reviews and adjustments

Phase 3: Implementation and Integration (Months 7-10)
   - System installation and setup
   - Integration with existing systems
   - Comprehensive testing and debugging
   - Performance optimization
   - Security testing and compliance

Phase 4: Testing and Validation (Months 11-12)
   - User acceptance testing
   - Performance and stress testing
   - Documentation review and approval
   - Training material preparation
   - Go-live readiness assessment

Phase 5: Deployment and Go-Live (Months 13-14)
   - Production deployment
   - User training and onboarding
   - Go-live support and monitoring
   - Issue resolution and stabilization
   - Success metrics validation

Phase 6: Post-Implementation Support (Months 15-16)
   - Ongoing monitoring and optimization
   - Knowledge transfer completion
   - Post-implementation review
   - Lessons learned documentation
   - Transition to operational support
        """.strip()
    
    def generate_gantt_data(self, timeline_content: str) -> Dict[str, Any]:
        """
        Extract Gantt chart data from timeline content
        
        Args:
            timeline_content: Generated timeline content
            
        Returns:
            Dictionary with Gantt chart compatible data
        """
        gantt_data = {
            "tasks": [],
            "phases": [],
            "milestones": []
        }
        
        # Simple extraction logic (can be enhanced)
        lines = timeline_content.split('\n')
        current_phase = None
        
        for line in lines:
            line = line.strip()
            if line.lower().startswith('phase') and ':' in line:
                # Extract phase information
                phase_info = line.split(':')
                phase_name = phase_info[0].strip()
                if len(phase_info) > 1 and '(' in phase_info[1]:
                    duration_part = phase_info[1].strip()
                    # Extract duration information
                    gantt_data["phases"].append({
                        "name": phase_name,
                        "description": duration_part,
                        "tasks": []
                    })
                    current_phase = len(gantt_data["phases"]) - 1
            elif line.startswith('-') and current_phase is not None:
                # Add task to current phase
                task_name = line[1:].strip()
                gantt_data["phases"][current_phase]["tasks"].append(task_name)
        
        return gantt_data
    
    def estimate_critical_path(self, timeline_content: str) -> List[str]:
        """
        Estimate critical path from timeline content
        
        Args:
            timeline_content: Generated timeline content
            
        Returns:
            List of critical path activities
        """
        critical_activities = []
        
        # Keywords that typically indicate critical path activities
        critical_keywords = [
            'design', 'development', 'testing', 'integration',
            'deployment', 'installation', 'configuration'
        ]
        
        lines = timeline_content.split('\n')
        for line in lines:
            line_lower = line.lower()
            if any(keyword in line_lower for keyword in critical_keywords):
                if line.strip().startswith('-'):
                    critical_activities.append(line.strip()[1:].strip())
        
        return critical_activities[:10]  # Limit to top 10 critical activities
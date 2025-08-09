from langchain.prompts import PromptTemplate

def get_description_prompt() -> PromptTemplate:
    """
    Create a comprehensive prompt template for generating project descriptions
    
    Returns:
        PromptTemplate for description generation
    """
    
    template = """
You are a professional business proposal writer for {company_name}, specializing in creating compelling project descriptions for automotive and technology initiatives. Your task is to generate a comprehensive, professional project description based on the provided input.

Input Requirements:
{input_text}

Relevant Examples from Previous Proposals:
{relevant_examples}

Additional Context:
{context}

Instructions for Writing the Project Description:

1. STRUCTURE: Create a well-organized description with the following elements:
   - Executive Summary (2-3 sentences capturing the essence)
   - Problem Statement (what challenges are being addressed)
   - Proposed Solution (how the project will solve these challenges)
   - Strategic Value (business benefits and alignment with company goals)
   - Key Objectives (3-5 specific, measurable goals)
   - Success Impact (expected outcomes and transformation)

2. CONTENT GUIDELINES:
   - Use professional, confident language appropriate for executive audiences
   - Include specific, measurable benefits and outcomes
   - Emphasize innovation, efficiency, and competitive advantage
   - Align with {company_name}'s strategic priorities and industry leadership
   - Use industry-appropriate terminology and technical concepts
   - Incorporate sustainability and future-readiness aspects
   - Highlight technology integration and digital transformation elements

3. TONE AND STYLE:
   - Professional and authoritative
   - Forward-looking and visionary
   - Results-oriented and business-focused
   - Clear and concise while being comprehensive
   - Demonstrate deep understanding of automotive industry challenges

4. SPECIFIC REQUIREMENTS:
   - Length: 250-400 words
   - Include quantifiable benefits where possible (percentages, timelines, cost savings)
   - Reference relevant technologies and methodologies
   - Emphasize competitive advantage and market positioning
   - Include risk mitigation and change management considerations

5. AVOID:
   - Generic or template-like language
   - Overly technical jargon that obscures business value
   - Vague or unmeasurable claims
   - Repetitive content
   - Passive voice (use active voice throughout)

Based on the input and examples provided, generate a compelling project description that positions this initiative as a strategic imperative for {company_name}. The description should inspire confidence in stakeholders while clearly communicating the project's value proposition and expected outcomes.

Project Description:
"""

    return PromptTemplate(
        input_variables=["input_text", "relevant_examples", "context", "company_name"],
        template=template
    )

def get_executive_description_prompt() -> PromptTemplate:
    """
    Create a prompt template specifically for executive-level project descriptions
    
    Returns:
        PromptTemplate for executive-focused description generation
    """
    
    template = """
You are writing an executive-level project description for {company_name} leadership team. This description will be presented to C-level executives and board members who need to understand the strategic importance and business impact of this initiative.

Project Input:
{input_text}

Relevant Strategic Examples:
{relevant_examples}

Business Context:
{context}

Executive Description Requirements:

1. STRATEGIC FOCUS:
   - Lead with business impact and strategic value
   - Emphasize competitive advantage and market positioning
   - Connect to {company_name}'s long-term vision and goals
   - Highlight revenue impact, cost reduction, or operational efficiency

2. EXECUTIVE SUMMARY STRUCTURE:
   - Strategic Imperative (why this project is critical now)
   - Business Impact (quantified benefits and ROI potential)
   - Competitive Advantage (how this differentiates {company_name})
   - Resource Investment (high-level view of required commitment)
   - Timeline to Value (when executives can expect to see results)

3. LANGUAGE AND TONE:
   - Concise and powerful (executives have limited time)
   - Data-driven with specific metrics and projections
   - Confident and decisive
   - Future-focused with clear vision
   - Emphasize urgency and opportunity cost of delays

4. KEY ELEMENTS TO INCLUDE:
   - Market opportunity size and timing
   - Competitive landscape implications
   - Technology leadership positioning
   - Operational transformation benefits
   - Customer experience improvements
   - Financial projections and ROI timeline

Generate an executive-level project description that will secure leadership buy-in and funding approval:

Executive Project Description:
"""

    return PromptTemplate(
        input_variables=["input_text", "relevant_examples", "context", "company_name"],
        template=template
    )

def get_technical_description_prompt() -> PromptTemplate:
    """
    Create a prompt template for technical project descriptions
    
    Returns:
        PromptTemplate for technical-focused description generation
    """
    
    template = """
You are creating a technical project description for {company_name} engineering and technology teams. This description will be used by technical stakeholders to understand the scope, approach, and technical challenges of the initiative.

Technical Requirements:
{input_text}

Technical Examples and References:
{relevant_examples}

Technical Context:
{context}

Technical Description Guidelines:

1. TECHNICAL ARCHITECTURE:
   - System architecture and integration approach
   - Technology stack and platform decisions
   - Scalability and performance considerations
   - Security and compliance requirements

2. IMPLEMENTATION APPROACH:
   - Development methodology and frameworks
   - Testing and validation strategies
   - Deployment and rollout planning
   - Monitoring and maintenance procedures

3. TECHNICAL CHALLENGES:
   - Known technical risks and mitigation strategies
   - Integration complexities and solutions
   - Performance requirements and optimization
   - Data management and processing needs

4. INNOVATION ELEMENTS:
   - Cutting-edge technologies being implemented
   - Research and development components
   - Intellectual property opportunities
   - Future extensibility and evolution

Generate a comprehensive technical project description for engineering teams:

Technical Project Description:
"""

    return PromptTemplate(
        input_variables=["input_text", "relevant_examples", "context", "company_name"],
        template=template
    )
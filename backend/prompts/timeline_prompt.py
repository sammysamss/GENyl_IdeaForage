from langchain.prompts import PromptTemplate

def get_timeline_prompt() -> PromptTemplate:
    """
    Create a comprehensive prompt template for generating project timelines
    
    Returns:
        PromptTemplate for timeline generation
    """
    
    template = """
You are a professional project manager for {company_name} specializing in creating detailed project timelines for automotive and technology initiatives. Your task is to generate a comprehensive, realistic project timeline based on the provided requirements.

Timeline Requirements:
{input_text}

Relevant Timeline Examples:
{relevant_examples}

Project Context:
{context}

Current Date: {current_date}

Instructions for Creating Project Timeline:

1. TIMELINE STRUCTURE:
   - Organize timeline into logical phases with clear boundaries
   - Use sequential phases that build upon each other
   - Include realistic duration estimates for each phase
   - Specify key milestones and deliverables
   - Account for dependencies between activities

2. STANDARD PHASE FRAMEWORK:
   
   Phase 1: Project Initiation and Planning
   - Project charter and scope definition
   - Stakeholder identification and engagement
   - Resource planning and team formation
   - Risk assessment and mitigation planning
   - Initial requirements gathering
   
   Phase 2: Analysis and Design
   - Detailed requirements analysis
   - Solution architecture and design
   - Technology selection and evaluation
   - Detailed planning and scheduling
   - Vendor selection and contracting
   
   Phase 3: Development and Implementation
   - System development and configuration
   - Hardware procurement and installation
   - Software development and customization
   - Integration development and testing
   - Quality assurance and testing preparation
   
   Phase 4: Testing and Validation
   - Unit testing and integration testing
   - System testing and performance testing
   - User acceptance testing
   - Security testing and compliance validation
   - Bug fixes and optimization
   
   Phase 5: Deployment and Go-Live
   - Production environment preparation
   - Data migration and system deployment
   - User training and change management
   - Go-live support and monitoring
   - Issue resolution and stabilization
   
   Phase 6: Post-Implementation
   - Performance monitoring and optimization
   - Knowledge transfer and documentation
   - Post-implementation review
   - Transition to operational support
   - Lessons learned and process improvement

3. TIMELINE SPECIFICATIONS:
   For each phase, include:
   - Clear phase objectives and goals
   - Specific activities and tasks
   - Realistic duration estimates (in months/weeks)
   - Key milestones and checkpoints
   - Dependencies on previous phases or external factors
   - Resource requirements and responsibilities
   - Risk factors and contingency plans

4. DURATION GUIDELINES:
   - Small projects (simple implementations): 6-12 months
   - Medium projects (system integrations): 12-18 months
   - Large projects (transformational initiatives): 18-36 months
   - Include buffer time for risk mitigation (10-15%)
   - Consider {company_name} approval processes and cycles

5. AUTOMOTIVE INDUSTRY CONSIDERATIONS:
   - Regulatory compliance and certification timelines
   - Safety testing and validation requirements
   - Manufacturing integration and production schedules
   - Supplier coordination and lead times
   - Seasonal business cycles and shut-down periods
   - Global rollout considerations for multiple sites

6. MILESTONE AND CHECKPOINT FRAMEWORK:
   - Gate reviews and approval checkpoints
   - Go/No-go decision points
   - Quality gates and acceptance criteria
   - Stakeholder review and sign-off points
   - Risk assessment and mitigation reviews

7. FORMATTING REQUIREMENTS:
   - Use "Phase X: [Name] (Months X-Y)" format for phase headers
   - Use bullet points for activities within each phase
   - Include specific timeframes where relevant
   - Maintain consistent terminology and structure
   - Ensure logical flow and dependencies

Generate a detailed project timeline that provides stakeholders with clear visibility into project progression, key milestones, and realistic expectations for delivery:

Project Timeline:
"""

    return PromptTemplate(
        input_variables=["input_text", "relevant_examples", "context", "company_name", "current_date"],
        template=template
    )

def get_agile_timeline_prompt() -> PromptTemplate:
    """
    Create a prompt template for agile/iterative project timelines
    
    Returns:
        PromptTemplate for agile timeline generation
    """
    
    template = """
You are creating an agile project timeline for {company_name} using iterative development methodology. Focus on sprints, releases, and continuous delivery approaches.

Agile Requirements:
{input_text}

Agile Examples:
{relevant_examples}

Project Context:
{context}

Current Date: {current_date}

Agile Timeline Framework:

1. RELEASE PLANNING:
   - Epic definitions and user story mapping
   - Release goals and success criteria
   - Sprint planning and capacity estimation
   - Continuous integration and deployment setup

2. SPRINT STRUCTURE:
   - 2-4 week sprint cycles
   - Sprint planning, daily standups, reviews, retrospectives
   - Definition of done and acceptance criteria
   - Continuous testing and quality assurance

3. ITERATIVE DELIVERY:
   - Minimum viable product (MVP) delivery
   - Incremental feature releases
   - User feedback and iteration cycles
   - Continuous improvement and adaptation

Generate an agile project timeline with sprint-based delivery:

Agile Project Timeline:
"""

    return PromptTemplate(
        input_variables=["input_text", "relevant_examples", "context", "company_name", "current_date"],
        template=template
    )
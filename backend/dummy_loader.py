from typing import Dict, Any, List
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

def load_dummy_proposals(vector_store) -> None:
    """
    Load dummy business proposals into the vector store for RAG context
    
    Args:
        vector_store: VectorStore instance to populate
    """
    
    # Sample business proposals for different industries and use cases
    dummy_proposals = [
        {
            "text": """
            Project Description: Digital Transformation Initiative for Manufacturing Operations
            
            Tata Motors seeks to modernize its manufacturing operations through comprehensive digital transformation. This initiative involves implementing IoT sensors across production lines, establishing real-time monitoring systems, and creating predictive maintenance capabilities. The project aims to reduce downtime by 30%, improve production efficiency by 25%, and enhance overall equipment effectiveness (OEE) to world-class standards.
            
            Key objectives include integrating smart sensors, implementing data analytics platforms, developing custom dashboards for real-time visibility, and training personnel on new digital tools. The transformation will position Tata Motors as a leader in Industry 4.0 adoption while significantly reducing operational costs and improving product quality.
            """,
            "metadata": {
                "section": "description",
                "industry": "manufacturing",
                "project_type": "digital_transformation",
                "company": "tata_motors",
                "priority": "high"
            }
        },
        {
            "text": """
            Project Deliverables: Complete Digital Manufacturing Solution
            
            1. Hardware Implementation
               - 500+ IoT sensors deployed across 12 production lines
               - 24 edge computing devices for real-time processing
               - Upgraded network infrastructure with 5G capabilities
               - Custom HMI (Human Machine Interface) panels
            
            2. Software Development
               - Real-time monitoring dashboard with 99.9% uptime
               - Predictive maintenance algorithms using machine learning
               - Mobile applications for field technicians
               - Integration with existing ERP systems
            
            3. Training & Documentation
               - Comprehensive training program for 200+ employees
               - Technical documentation and user manuals
               - Video tutorials and e-learning modules
               - Ongoing support and maintenance procedures
            
            4. Performance Metrics
               - 30% reduction in unplanned downtime
               - 25% improvement in production efficiency
               - 40% faster fault detection and resolution
               - ROI achievement within 18 months
            """,
            "metadata": {
                "section": "deliverables",
                "industry": "manufacturing",
                "project_type": "digital_transformation",
                "company": "tata_motors"
            }
        },
        {
            "text": """
            Project Timeline: 18-Month Implementation Schedule
            
            Phase 1: Planning & Design (Months 1-3)
            - Detailed site assessment and requirements gathering
            - Architecture design and technology selection
            - Vendor partnerships and procurement planning
            - Project team formation and role assignments
            
            Phase 2: Infrastructure Setup (Months 4-8)
            - Network infrastructure upgrades
            - IoT sensor installation and testing
            - Edge computing device deployment
            - Initial software development and testing
            
            Phase 3: Software Development (Months 6-12)
            - Dashboard development and user interface design
            - Machine learning model development and training
            - Mobile application development
            - System integration and API development
            
            Phase 4: Testing & Validation (Months 13-15)
            - Comprehensive system testing
            - Performance optimization and fine-tuning
            - User acceptance testing with key stakeholders
            - Security audits and compliance verification
            
            Phase 5: Deployment & Training (Months 16-18)
            - Full system deployment across all production lines
            - Employee training programs and certification
            - Go-live support and monitoring
            - Post-implementation review and optimization
            """,
            "metadata": {
                "section": "timeline",
                "duration": "18_months",
                "project_type": "digital_transformation",
                "company": "tata_motors"
            }
        },
        {
            "text": """
            Cost Breakdown: Total Project Investment $2.8M
            
            1. Hardware & Infrastructure: $1,200,000 (43%)
               - IoT sensors and devices: $400,000
               - Edge computing hardware: $300,000
               - Network infrastructure: $250,000
               - HMI panels and displays: $150,000
               - Installation and setup: $100,000
            
            2. Software Development: $800,000 (29%)
               - Custom dashboard development: $300,000
               - Machine learning algorithms: $200,000
               - Mobile applications: $150,000
               - System integration: $150,000
            
            3. Training & Change Management: $400,000 (14%)
               - Employee training programs: $200,000
               - Documentation and materials: $100,000
               - Change management consulting: $100,000
            
            4. Project Management & Support: $300,000 (11%)
               - Project management office: $150,000
               - Technical support and maintenance: $100,000
               - Contingency and risk management: $50,000
            
            5. Ongoing Annual Costs: $200,000
               - Software licensing and subscriptions: $100,000
               - Maintenance and support: $75,000
               - Training and updates: $25,000
            """,
            "metadata": {
                "section": "cost",
                "total_budget": "2800000",
                "currency": "USD",
                "project_type": "digital_transformation",
                "company": "tata_motors"
            }
        },
        {
            "text": """
            Scope of Work: Comprehensive Digital Manufacturing Implementation
            
            In Scope:
            - Complete digital transformation of 12 production lines
            - Implementation of IoT sensors and edge computing infrastructure
            - Development of real-time monitoring and predictive maintenance systems
            - Integration with existing ERP and MES systems
            - Training of all production and maintenance personnel
            - 24/7 technical support for first 6 months post-deployment
            - Performance monitoring and optimization services
            - Documentation and knowledge transfer
            
            Out of Scope:
            - Modification of existing production equipment beyond sensor integration
            - Integration with third-party vendor systems not specified
            - Training for personnel outside of production and maintenance teams
            - Hardware warranty beyond standard manufacturer terms
            - Customization requests not defined in original requirements
            - Data migration from legacy systems older than 5 years
            - Compliance with regulations outside of current manufacturing standards
            
            Assumptions:
            - Tata Motors will provide dedicated project workspace
            - Existing network infrastructure supports minimum bandwidth requirements
            - Key stakeholders will be available for regular project meetings
            - Production schedules can accommodate installation windows
            - All necessary permits and approvals will be obtained by client
            
            Dependencies:
            - Completion of network infrastructure upgrades
            - Availability of skilled personnel for training
            - Timely procurement of specialized hardware components
            - Coordination with existing system vendors
            """,
            "metadata": {
                "section": "scope",
                "project_type": "digital_transformation",
                "company": "tata_motors",
                "complexity": "high"
            }
        },
        {
            "text": """
            Project Description: Advanced Driver Assistance Systems (ADAS) Development
            
            Tata Motors aims to develop next-generation ADAS features for its upcoming electric vehicle lineup. This project involves creating sophisticated driver assistance technologies including adaptive cruise control, lane departure warning, automatic emergency braking, and parking assistance systems. The initiative will leverage AI-powered computer vision, sensor fusion, and machine learning algorithms to enhance vehicle safety and driver experience.
            
            The project encompasses hardware integration, software development, extensive testing, and regulatory compliance. Key focus areas include developing robust algorithms for various driving conditions, ensuring system reliability in diverse weather conditions, and achieving international safety standards. The ADAS system will differentiate Tata Motors' electric vehicles in the competitive automotive market while establishing the company as a technology leader in autonomous driving capabilities.
            """,
            "metadata": {
                "section": "description",
                "industry": "automotive",
                "project_type": "adas_development",
                "company": "tata_motors",
                "technology": "AI_ML"
            }
        },
        {
            "text": """
            Project Deliverables: Complete ADAS Solution for Electric Vehicles
            
            1. Hardware Components
               - LiDAR sensors (4 units per vehicle)
               - High-resolution cameras (8 units per vehicle)
               - Radar sensors (6 units per vehicle)
               - Central processing unit with AI acceleration
               - Sensor fusion algorithms and calibration tools
            
            2. Software Development
               - Object detection and classification algorithms
               - Path planning and trajectory optimization
               - Real-time sensor data processing
               - Human-machine interface for driver interaction
               - Over-the-air update capabilities
            
            3. Safety Features
               - Adaptive cruise control with stop-and-go functionality
               - Lane keeping assist and lane departure warning
               - Automatic emergency braking for vehicles and pedestrians
               - Blind spot monitoring and cross-traffic alert
               - Parking assistance with 360-degree camera view
            
            4. Testing & Validation
               - Comprehensive test suite covering 1000+ scenarios
               - Weather and lighting condition testing
               - Regulatory compliance documentation
               - Performance benchmarking against industry standards
               - Real-world testing on proving grounds and public roads
            """,
            "metadata": {
                "section": "deliverables",
                "industry": "automotive",
                "project_type": "adas_development",
                "company": "tata_motors"
            }
        },
        {
            "text": """
            Project Timeline: 24-Month ADAS Development Program
            
            Phase 1: Research & Planning (Months 1-4)
            - Market research and competitive analysis
            - Technical specifications and requirements definition
            - Regulatory compliance planning
            - Supplier partnerships and technology selection
            
            Phase 2: Hardware Development (Months 5-10)
            - Sensor integration and calibration
            - Hardware prototyping and testing
            - Central processing unit development
            - Electrical architecture design
            
            Phase 3: Software Development (Months 8-16)
            - AI algorithm development and training
            - Sensor fusion software implementation
            - User interface development
            - System integration and optimization
            
            Phase 4: Testing & Validation (Months 17-22)
            - Laboratory testing and simulation
            - Test track validation and optimization
            - Real-world testing under various conditions
            - Regulatory compliance testing and certification
            
            Phase 5: Production Preparation (Months 23-24)
            - Manufacturing process optimization
            - Quality control procedures implementation
            - Final system validation and approval
            - Production line setup and training
            """,
            "metadata": {
                "section": "timeline",
                "duration": "24_months",
                "project_type": "adas_development",
                "company": "tata_motors"
            }
        },
        {
            "text": """
            Cost Breakdown: ADAS Development Investment $4.2M

            1. Research & Development: $1,500,000 (36%)
               - AI algorithm development: $600,000
               - Sensor fusion technology: $400,000
               - Software development: $300,000
               - Research partnerships: $200,000

            2. Hardware & Components: $1,200,000 (29%)
               - LiDAR sensors: $400,000
               - Camera systems: $300,000
               - Radar sensors: $250,000
               - Processing units: $200,000
               - Integration hardware: $50,000

            3. Testing & Validation: $800,000 (19%)
               - Test track development: $300,000
               - Simulation software and tools: $200,000
               - On-road testing: $300,000

            4. Project Management & Miscellaneous: $700,000 (16%)
               - Regulatory compliance: $250,000
               - Documentation and reporting: $200,000
               - Contingency and overhead: $250,000
            """,
            "metadata": {
                "section": "cost",
                "total_budget": "4200000",
                "currency": "USD",
                "project_type": "adas_development",
                "company": "tata_motors"
            }
        }
    ]
    
    # Add proposals to vector store
    try:
        for i, proposal in enumerate(dummy_proposals):
            vector_store.add_document(
                text=proposal["text"],
                metadata=proposal["metadata"]
            )
        logger.info(f"Successfully loaded {len(dummy_proposals)} dummy proposals into vector store")
    except Exception as e:
        logger.error(f"Error loading dummy proposals: {str(e)}")
        raise